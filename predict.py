"""
模型預測和可視化腳本
支持單張圖像預測和批量預測，生成帶有彩色遮罩的可視化結果
計算並保存詳細的評估指標（IoU, Dice, F1, Precision, Recall）
"""
from __future__ import annotations

import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
import csv
from sklearn.metrics import precision_score, recall_score, f1_score

from ultrasound_seg import TrainingConfig, load_config
from ultrasound_seg.models import build_model
from ultrasound_seg.data.transforms import build_transforms


class UltrasoundPredictor:
    """超音波腫瘤分割預測器"""
    
    def __init__(self, config_path: str, checkpoint_path: str, use_tta: bool = False):
        """
        初始化預測器
        
        Args:
            config_path: 配置文件路徑
            checkpoint_path: 模型權重路徑
            use_tta: 是否使用 Test Time Augmentation
        """
        self.cfg = load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_tta = use_tta
        
        # 載入模型
        self.model = build_model(self.cfg.model, self.cfg.dataset.num_classes)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # 設置 TTA（簡化版本，不依賴外部文件）
        self.use_tta = use_tta
        
        # 數據預處理
        self.transform = build_transforms(self.cfg.augmentations, is_train=False)
        
        # 類別顏色映射 (BGR 格式，用於 OpenCV)
        self.class_colors = {
            0: (0, 0, 0),        # 背景 - 黑色（透明）
            1: (0, 255, 0),      # 良性 - 綠色
            2: (0, 0, 255),      # 惡性 - 紅色
        }
        
        # 類別名稱
        self.class_names = {
            0: "Background",
            1: "Benign",
            2: "Malignant"
        }
        
        print(f"✅ 模型已載入: {checkpoint_path}")
        print(f"📱 設備: {self.device}")
        print(f"🔄 TTA: {'啟用' if use_tta else '停用'}")
        print(f"🎨 類別顏色: 良性=綠色, 惡性=紅色")
    
    def predict_single_image(self, image_path: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        預測單張圖像
        
        Args:
            image_path: 圖像路徑
            
        Returns:
            original_image: 原始圖像 (RGB)
            prediction: 預測遮罩 (H, W)
            metrics: 預測統計信息
        """
        # 載入圖像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"無法載入圖像: {image_path}")
        
        original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = original_image.shape[:2]
        
        # 預測
        if self.use_tta:
            prediction_prob = self._predict_with_tta(original_image)
        else:
            # 標準預測
            augmented = self.transform(image=original_image)
            input_tensor = augmented['image'].unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(input_tensor)
                prediction_prob = F.softmax(output, dim=1)
        
        # 轉換為類別預測
        prediction = torch.argmax(prediction_prob, dim=1).squeeze().cpu().numpy()
        
        # 計算統計信息
        metrics = self._calculate_metrics(prediction, original_size)
        
        return original_image, prediction, metrics
    
    def _calculate_metrics(self, prediction: np.ndarray, original_size: Tuple[int, int]) -> Dict:
        """計算預測統計信息"""
        total_pixels = prediction.size
        
        metrics = {
            "image_size": original_size,
            "total_pixels": total_pixels,
            "class_pixels": {},
            "class_percentages": {},
        }
        
        for class_id in range(self.cfg.dataset.num_classes):
            pixels = np.sum(prediction == class_id)
            percentage = (pixels / total_pixels) * 100
            
            metrics["class_pixels"][class_id] = int(pixels)
            metrics["class_percentages"][class_id] = percentage
        
        return metrics
    
    def _predict_with_tta(self, image: np.ndarray) -> torch.Tensor:
        """簡化的 TTA 預測"""
        predictions = []
        
        # TTA 變換列表
        transforms = [
            lambda x: x,  # 原始
            lambda x: np.fliplr(x),  # 水平翻轉
            lambda x: np.flipud(x),  # 垂直翻轉
        ]
        
        inverse_transforms = [
            lambda x: x,
            lambda x: torch.flip(x, dims=[3]),  # 水平翻轉逆變換
            lambda x: torch.flip(x, dims=[2]),  # 垂直翻轉逆變換
        ]
        
        for transform, inverse_transform in zip(transforms, inverse_transforms):
            # 應用變換
            transformed_image = transform(image)
            
            # 預測
            augmented = self.transform(image=transformed_image)
            input_tensor = augmented['image'].unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(input_tensor)
                prob = F.softmax(output, dim=1)
                
                # 應用逆變換
                prob_inverse = inverse_transform(prob)
                predictions.append(prob_inverse)
        
        # 平均所有預測
        return torch.stack(predictions).mean(dim=0)
    
    def calculate_metrics_with_gt(self, prediction: np.ndarray, ground_truth: np.ndarray) -> Dict:
        """
        計算與真實標籤的評估指標
        
        Args:
            prediction: 預測結果 (H, W)
            ground_truth: 真實標籤 (H, W)
            
        Returns:
            包含各種評估指標的字典
        """
        # 確保尺寸匹配
        if prediction.shape != ground_truth.shape:
            prediction = cv2.resize(
                prediction.astype(np.uint8), 
                (ground_truth.shape[1], ground_truth.shape[0]), 
                interpolation=cv2.INTER_NEAREST
            )
        
        # 展平為一維數組
        pred_flat = prediction.flatten()
        gt_flat = ground_truth.flatten()
        
        # 計算各類別的指標
        metrics = {}
        
        # 整體指標
        metrics['overall_accuracy'] = np.mean(pred_flat == gt_flat)
        
        # 各類別指標
        for class_id in range(self.cfg.dataset.num_classes):
            class_name = self.class_names[class_id].lower()
            
            # 二分類指標（當前類別 vs 其他）
            pred_binary = (pred_flat == class_id).astype(int)
            gt_binary = (gt_flat == class_id).astype(int)
            
            if gt_binary.sum() > 0:  # 如果該類別存在
                # IoU
                intersection = np.logical_and(pred_binary, gt_binary).sum()
                union = np.logical_or(pred_binary, gt_binary).sum()
                iou = intersection / union if union > 0 else 0.0
                
                # Dice
                dice = 2 * intersection / (pred_binary.sum() + gt_binary.sum()) if (pred_binary.sum() + gt_binary.sum()) > 0 else 0.0
                
                # Precision, Recall, F1
                if pred_binary.sum() > 0:
                    precision = precision_score(gt_binary, pred_binary, zero_division=0)
                    recall = recall_score(gt_binary, pred_binary, zero_division=0)
                    f1 = f1_score(gt_binary, pred_binary, zero_division=0)
                else:
                    precision = recall = f1 = 0.0
                
                metrics[f'{class_name}_iou'] = iou
                metrics[f'{class_name}_dice'] = dice
                metrics[f'{class_name}_precision'] = precision
                metrics[f'{class_name}_recall'] = recall
                metrics[f'{class_name}_f1'] = f1
        
        # 平均指標（排除背景）
        if self.cfg.dataset.num_classes > 2:
            tumor_classes = [self.class_names[i].lower() for i in range(1, self.cfg.dataset.num_classes)]
            
            metrics['mean_tumor_iou'] = np.mean([metrics[f'{cls}_iou'] for cls in tumor_classes])
            metrics['mean_tumor_dice'] = np.mean([metrics[f'{cls}_dice'] for cls in tumor_classes])
            metrics['mean_tumor_precision'] = np.mean([metrics[f'{cls}_precision'] for cls in tumor_classes])
            metrics['mean_tumor_recall'] = np.mean([metrics[f'{cls}_recall'] for cls in tumor_classes])
            metrics['mean_tumor_f1'] = np.mean([metrics[f'{cls}_f1'] for cls in tumor_classes])
        
        return metrics
    
    def create_overlay_visualization(self, 
                                   original_image: np.ndarray, 
                                   prediction: np.ndarray,
                                   alpha: float = 0.4,
                                   show_legend: bool = True) -> np.ndarray:
        """
        創建遮罩覆蓋可視化
        
        Args:
            original_image: 原始圖像 (RGB)
            prediction: 預測遮罩
            alpha: 遮罩透明度 (0-1)
            show_legend: 是否顯示圖例
            
        Returns:
            overlay_image: 覆蓋後的圖像
        """
        # 確保尺寸匹配
        if prediction.shape != original_image.shape[:2]:
            prediction = cv2.resize(
                prediction.astype(np.uint8), 
                (original_image.shape[1], original_image.shape[0]), 
                interpolation=cv2.INTER_NEAREST
            )
        
        # 創建彩色遮罩
        colored_mask = np.zeros_like(original_image)
        
        for class_id, color in self.class_colors.items():
            if class_id == 0:  # 跳過背景
                continue
            mask = (prediction == class_id)
            colored_mask[mask] = color[::-1]  # BGR -> RGB
        
        # 創建覆蓋圖像
        overlay = original_image.copy()
        
        # 只在有預測的地方應用遮罩
        mask_area = prediction > 0
        overlay[mask_area] = (
            (1 - alpha) * original_image[mask_area] + 
            alpha * colored_mask[mask_area]
        ).astype(np.uint8)
        
        return overlay
    
    def create_detailed_visualization(self, 
                                    original_image: np.ndarray,
                                    prediction: np.ndarray,
                                    metrics: Dict,
                                    save_path: Optional[str] = None) -> np.ndarray:
        """
        創建詳細的可視化結果（包含統計信息）
        
        Args:
            original_image: 原始圖像
            prediction: 預測遮罩
            metrics: 預測統計
            save_path: 保存路徑（可選）
            
        Returns:
            完整的可視化圖像
        """
        # 創建子圖
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 原始圖像
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image", fontsize=14)
        axes[0].axis('off')
        
        # 預測遮罩
        axes[1].imshow(prediction, cmap='tab10', vmin=0, vmax=self.cfg.dataset.num_classes-1)
        axes[1].set_title("Prediction Mask", fontsize=14)
        axes[1].axis('off')
        
        # 覆蓋圖像
        overlay = self.create_overlay_visualization(original_image, prediction)
        axes[2].imshow(overlay)
        axes[2].set_title("Overlay (α=0.4)", fontsize=14)
        axes[2].axis('off')
        
        # 添加圖例和統計信息
        legend_elements = []
        stats_text = []
        
        for class_id in range(self.cfg.dataset.num_classes):
            if class_id == 0:
                continue  # 跳過背景
            
            color = np.array(self.class_colors[class_id][::-1]) / 255.0  # BGR->RGB, 歸一化
            name = self.class_names[class_id]
            percentage = metrics["class_percentages"][class_id]
            pixels = metrics["class_pixels"][class_id]
            
            # 圖例
            legend_elements.append(
                patches.Patch(color=color, label=f"{name} ({percentage:.1f}%)")
            )
            
            # 統計文本
            stats_text.append(f"{name}: {pixels:,} pixels ({percentage:.1f}%)")
        
        # 添加圖例到最後一個子圖
        axes[2].legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1))
        
        # 添加總體統計
        total_tumor_pixels = sum(metrics["class_pixels"][i] for i in range(1, self.cfg.dataset.num_classes))
        total_tumor_percentage = sum(metrics["class_percentages"][i] for i in range(1, self.cfg.dataset.num_classes))
        
        fig.suptitle(
            f"Ultrasound Tumor Segmentation Results\n"
            f"Image Size: {metrics['image_size'][1]}×{metrics['image_size'][0]} | "
            f"Total Tumor: {total_tumor_pixels:,} pixels ({total_tumor_percentage:.1f}%)",
            fontsize=16, y=0.95
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"💾 可視化結果已保存: {save_path}")
        
        # 轉換為 numpy 數組
        fig.canvas.draw()
        result_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        result_image = result_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return result_image
    
    def predict_batch(self, 
                     input_dir: str, 
                     output_dir: str, 
                     gt_dir: str = None,
                     image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.tif', '.bmp']):
        """
        批量預測
        
        Args:
            input_dir: 輸入圖像目錄
            output_dir: 輸出目錄
            gt_dir: 真實標籤目錄（可選，用於計算評估指標）
            image_extensions: 支持的圖像格式
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 創建子目錄
        (output_path / "overlays").mkdir(exist_ok=True)
        (output_path / "masks").mkdir(exist_ok=True)
        (output_path / "detailed").mkdir(exist_ok=True)
        
        # 找到所有圖像文件
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"❌ 在 {input_dir} 中找不到圖像文件")
            return
        
        print(f"🔍 找到 {len(image_files)} 張圖像")
        
        # 批量處理
        results_summary = []
        evaluation_metrics = []
        
        for image_file in tqdm(image_files, desc="預測中"):
            try:
                # 預測
                original_image, prediction, metrics = self.predict_single_image(str(image_file))
                
                # 文件名（不含擴展名）
                base_name = image_file.stem
                
                # 保存覆蓋圖像
                overlay = self.create_overlay_visualization(original_image, prediction)
                overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_path / "overlays" / f"{base_name}_overlay.png"), overlay_bgr)
                
                # 保存預測遮罩
                mask_colored = np.zeros((*prediction.shape, 3), dtype=np.uint8)
                for class_id, color in self.class_colors.items():
                    mask_colored[prediction == class_id] = color[::-1]  # BGR->RGB
                
                cv2.imwrite(str(output_path / "masks" / f"{base_name}_mask.png"), 
                           cv2.cvtColor(mask_colored, cv2.COLOR_RGB2BGR))
                
                # 保存詳細可視化
                detailed_path = output_path / "detailed" / f"{base_name}_detailed.png"
                self.create_detailed_visualization(original_image, prediction, metrics, str(detailed_path))
                
                # 記錄基本結果
                result_entry = {
                    "filename": image_file.name,
                    "benign_percentage": metrics["class_percentages"].get(1, 0),
                    "malignant_percentage": metrics["class_percentages"].get(2, 0),
                    "total_tumor_percentage": sum(metrics["class_percentages"][i] for i in range(1, self.cfg.dataset.num_classes))
                }
                
                # 如果有真實標籤，計算評估指標
                if gt_dir:
                    gt_path = Path(gt_dir)
                    # 嘗試找到對應的真實標籤文件
                    possible_gt_files = [
                        gt_path / f"{base_name}.png",
                        gt_path / f"{base_name}.jpg", 
                        gt_path / f"{base_name}.tif",
                        gt_path / f"{base_name}_mask.png",
                        gt_path / f"{base_name}_gt.png"
                    ]
                    
                    gt_file = None
                    for possible_file in possible_gt_files:
                        if possible_file.exists():
                            gt_file = possible_file
                            break
                    
                    if gt_file:
                        # 載入真實標籤
                        gt_mask = cv2.imread(str(gt_file), cv2.IMREAD_GRAYSCALE)
                        if gt_mask is not None:
                            # 如果是多類別標籤，需要轉換
                            if self.cfg.dataset.num_classes == 3:
                                # 假設 gt_mask 中 0=背景, 255=腫瘤，需要根據目錄區分良性/惡性
                                # 這裡簡化處理，可以根據實際情況調整
                                gt_multiclass = np.zeros_like(gt_mask)
                                gt_multiclass[gt_mask == 255] = 1  # 假設都是良性，實際使用時需要調整
                            else:
                                gt_multiclass = gt_mask
                            
                            # 計算評估指標
                            eval_metrics = self.calculate_metrics_with_gt(prediction, gt_multiclass)
                            eval_entry = {"filename": image_file.name, **eval_metrics}
                            evaluation_metrics.append(eval_entry)
                            
                            # 添加到結果摘要
                            result_entry.update(eval_metrics)
                
                results_summary.append(result_entry)
                
            except Exception as e:
                print(f"❌ 處理 {image_file.name} 時出錯: {e}")
        
        # 保存結果摘要
        self._save_results_summary(results_summary, output_path / "results_summary.csv")
        
        # 如果有評估指標，保存詳細評估結果和平均值
        if evaluation_metrics:
            self._save_evaluation_metrics(evaluation_metrics, output_path / "evaluation_metrics.csv")
            self._save_average_metrics(evaluation_metrics, output_path / "average_metrics.csv")
        
        print(f"✅ 批量預測完成！結果保存在: {output_path}")
    
    def _save_results_summary(self, results: List[Dict], save_path: Path):
        """保存結果摘要到 CSV"""
        with open(save_path, 'w', newline='', encoding='utf-8') as f:
            if results:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
        
        print(f"📊 結果摘要已保存: {save_path}")
    
    def _save_evaluation_metrics(self, metrics: List[Dict], save_path: Path):
        """保存詳細評估指標到 CSV"""
        with open(save_path, 'w', newline='', encoding='utf-8') as f:
            if metrics:
                writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
                writer.writeheader()
                writer.writerows(metrics)
        
        print(f"📊 評估指標已保存: {save_path}")
    
    def _save_average_metrics(self, metrics: List[Dict], save_path: Path):
        """計算並保存平均評估指標"""
        if not metrics:
            return
        
        # 計算平均值（排除 filename 欄位）
        numeric_keys = [k for k in metrics[0].keys() if k != 'filename' and isinstance(metrics[0][k], (int, float))]
        
        averages = {}
        for key in numeric_keys:
            values = [m[key] for m in metrics if isinstance(m[key], (int, float))]
            if values:
                averages[key] = np.mean(values)
        
        # 保存平均值
        with open(save_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['metric', 'average_value'])
            writer.writeheader()
            for metric, value in averages.items():
                writer.writerow({'metric': metric, 'average_value': value})
        
        print(f"📊 平均指標已保存: {save_path}")
        
        # 打印關鍵指標
        print(f"\n📈 平均評估指標:")
        key_metrics = ['overall_accuracy', 'mean_tumor_iou', 'mean_tumor_dice', 'mean_tumor_f1']
        for metric in key_metrics:
            if metric in averages:
                print(f"   {metric}: {averages[metric]:.4f}")
        
        # 各類別指標
        for class_id in range(1, self.cfg.dataset.num_classes):
            class_name = self.class_names[class_id].lower()
            class_metrics = [f'{class_name}_iou', f'{class_name}_dice', f'{class_name}_f1']
            print(f"\n   {self.class_names[class_id]} 指標:")
            for metric in class_metrics:
                if metric in averages:
                    print(f"     {metric}: {averages[metric]:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Ultrasound Tumor Segmentation Prediction")
    parser.add_argument("--config", type=str, required=True, help="配置文件路徑")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型權重路徑")
    parser.add_argument("--input", type=str, required=True, help="輸入圖像或目錄路徑")
    parser.add_argument("--output", type=str, default="./predictions", help="輸出目錄")
    parser.add_argument("--tta", action="store_true", help="使用 Test Time Augmentation")
    parser.add_argument("--alpha", type=float, default=0.4, help="遮罩透明度 (0-1)")
    parser.add_argument("--gt_dir", type=str, help="真實標籤目錄（用於計算評估指標）")
    
    args = parser.parse_args()
    
    # 檢查輸入
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ 輸入路徑不存在: {args.input}")
        return
    
    # 創建預測器
    predictor = UltrasoundPredictor(args.config, args.checkpoint, args.tta)
    
    if input_path.is_file():
        # 單張圖像預測
        print(f"🔍 預測單張圖像: {args.input}")
        
        try:
            original_image, prediction, metrics = predictor.predict_single_image(args.input)
            
            # 創建輸出目錄
            output_path = Path(args.output)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # 保存結果
            base_name = input_path.stem
            
            # 詳細可視化
            detailed_path = output_path / f"{base_name}_detailed.png"
            predictor.create_detailed_visualization(original_image, prediction, metrics, str(detailed_path))
            
            # 簡單覆蓋
            overlay = predictor.create_overlay_visualization(original_image, prediction, args.alpha)
            overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path / f"{base_name}_overlay.png"), overlay_bgr)
            
            # 打印統計
            print(f"\n📊 預測結果:")
            print(f"   圖像尺寸: {metrics['image_size'][1]}×{metrics['image_size'][0]}")
            for class_id in range(1, predictor.cfg.dataset.num_classes):
                name = predictor.class_names[class_id]
                percentage = metrics["class_percentages"][class_id]
                pixels = metrics["class_pixels"][class_id]
                print(f"   {name}: {pixels:,} pixels ({percentage:.2f}%)")
            
            print(f"\n✅ 結果已保存到: {output_path}")
            
        except Exception as e:
            print(f"❌ 預測失敗: {e}")
    
    elif input_path.is_dir():
        # 批量預測
        print(f"🔍 批量預測目錄: {args.input}")
        if args.gt_dir:
            print(f"📊 真實標籤目錄: {args.gt_dir}")
        predictor.predict_batch(args.input, args.output, args.gt_dir)
    
    else:
        print(f"❌ 無效的輸入路徑: {args.input}")


if __name__ == "__main__":
    main()
