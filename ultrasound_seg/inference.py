"""推理和 Test Time Augmentation 實現"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


class TTAInference:
    """Test Time Augmentation 推理類"""
    
    def __init__(self, model: torch.nn.Module, device: str = "cuda"):
        self.model = model
        self.device = device
        self.model.eval()
        
        # TTA 變換列表
        self.tta_transforms = [
            # 原始圖像
            A.Compose([ToTensorV2()]),
            # 水平翻轉
            A.Compose([A.HorizontalFlip(p=1.0), ToTensorV2()]),
            # 垂直翻轉
            A.Compose([A.VerticalFlip(p=1.0), ToTensorV2()]),
            # 旋轉 90 度
            A.Compose([A.Rotate(limit=90, p=1.0, border_mode=0), ToTensorV2()]),
            # 旋轉 -90 度
            A.Compose([A.Rotate(limit=-90, p=1.0, border_mode=0), ToTensorV2()]),
            # 水平+垂直翻轉
            A.Compose([
                A.HorizontalFlip(p=1.0), 
                A.VerticalFlip(p=1.0), 
                ToTensorV2()
            ]),
        ]
        
        # 對應的逆變換
        self.inverse_transforms = [
            lambda x: x,  # 原始
            lambda x: torch.flip(x, dims=[3]),  # 水平翻轉逆變換
            lambda x: torch.flip(x, dims=[2]),  # 垂直翻轉逆變換
            lambda x: torch.rot90(x, k=-1, dims=[2, 3]),  # 旋轉 90 度逆變換
            lambda x: torch.rot90(x, k=1, dims=[2, 3]),   # 旋轉 -90 度逆變換
            lambda x: torch.flip(torch.flip(x, dims=[3]), dims=[2]),  # 雙翻轉逆變換
        ]
    
    def predict_single(self, image: np.ndarray) -> torch.Tensor:
        """單次預測（無 TTA）"""
        # 預處理
        transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        augmented = transform(image=image)
        input_tensor = augmented['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            return torch.softmax(output, dim=1)
    
    def predict_with_tta(self, image: np.ndarray, use_all_transforms: bool = True) -> torch.Tensor:
        """使用 TTA 的預測"""
        original_size = image.shape[:2]
        
        # 預處理：resize 到 512x512
        resize_transform = A.Resize(512, 512)
        resized = resize_transform(image=image)['image']
        
        predictions = []
        
        # 選擇使用的變換
        transforms_to_use = self.tta_transforms if use_all_transforms else self.tta_transforms[:4]
        inverse_to_use = self.inverse_transforms if use_all_transforms else self.inverse_transforms[:4]
        
        for i, (transform, inverse_transform) in enumerate(zip(transforms_to_use, inverse_to_use)):
            # 應用變換
            augmented = transform(image=resized)
            input_tensor = augmented['image'].unsqueeze(0).to(self.device)
            
            # 正規化（如果變換中沒有包含）
            if not any(isinstance(t, A.Normalize) for t in transform.transforms):
                input_tensor = F.normalize(input_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            
            # 預測
            with torch.no_grad():
                output = self.model(input_tensor)
                prob = torch.softmax(output, dim=1)
                
                # 應用逆變換
                prob_inverse = inverse_transform(prob)
                predictions.append(prob_inverse)
        
        # 平均所有預測
        final_prediction = torch.stack(predictions).mean(dim=0)
        
        # Resize 回原始尺寸
        final_prediction = F.interpolate(
            final_prediction, 
            size=original_size, 
            mode='bilinear', 
            align_corners=False
        )
        
        return final_prediction
    
    def predict_with_multiscale_tta(self, image: np.ndarray, scales: List[float] = [0.8, 1.0, 1.2]) -> torch.Tensor:
        """多尺度 + TTA 預測"""
        original_size = image.shape[:2]
        all_predictions = []
        
        for scale in scales:
            # 縮放圖像
            new_size = (int(original_size[0] * scale), int(original_size[1] * scale))
            scale_transform = A.Resize(new_size[0], new_size[1])
            scaled_image = scale_transform(image=image)['image']
            
            # 對縮放後的圖像進行 TTA
            scaled_pred = self.predict_with_tta(scaled_image, use_all_transforms=False)
            
            # Resize 回原始尺寸
            scaled_pred = F.interpolate(
                scaled_pred, 
                size=original_size, 
                mode='bilinear', 
                align_corners=False
            )
            
            all_predictions.append(scaled_pred)
        
        # 平均所有尺度的預測
        return torch.stack(all_predictions).mean(dim=0)


def post_process_prediction(prediction: torch.Tensor, 
                          min_area: int = 100,
                          apply_crf: bool = False) -> torch.Tensor:
    """後處理預測結果"""
    import cv2
    from scipy import ndimage
    
    # 轉換為 numpy
    pred_np = prediction.squeeze().cpu().numpy()
    pred_class = np.argmax(pred_np, axis=0).astype(np.uint8)
    
    # 移除小區域
    for class_id in range(1, pred_np.shape[0]):  # 跳過背景
        mask = (pred_class == class_id)
        if mask.sum() > 0:
            # 形態學操作
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # 移除小連通區域
            labeled, num_features = ndimage.label(mask)
            for label_id in range(1, num_features + 1):
                component = (labeled == label_id)
                if component.sum() < min_area:
                    pred_class[component] = 0  # 設為背景
                else:
                    pred_class[component] = class_id
    
    # 可選：應用 CRF（需要安裝 pydensecrf）
    if apply_crf:
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import unary_from_softmax
            
            # 實施 CRF 後處理
            # 這裡可以添加 CRF 實現
            pass
        except ImportError:
            print("⚠️  pydensecrf 未安裝，跳過 CRF 後處理")
    
    return torch.from_numpy(pred_class).long()


# 使用示例
def example_usage():
    """使用示例"""
    # 假設已有訓練好的模型
    # model = load_trained_model("path/to/checkpoint.pth")
    # tta_inference = TTAInference(model, device="cuda")
    
    # 單張圖像預測
    # image = cv2.imread("path/to/image.jpg")
    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 普通預測
    # pred_single = tta_inference.predict_single(image)
    
    # TTA 預測
    # pred_tta = tta_inference.predict_with_tta(image)
    
    # 多尺度 TTA 預測
    # pred_multiscale = tta_inference.predict_with_multiscale_tta(image)
    
    # 後處理
    # final_pred = post_process_prediction(pred_multiscale)
    
    pass
