"""
超音波腫瘤分割預測和評估腳本
支持多種任務類型：multiclass, single_class, malignant_only, benign_only
生成詳細的對比可視化和評估指標
"""
from __future__ import annotations

import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，確保可以在無GUI環境下保存圖片
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from tqdm import tqdm
import csv
from sklearn.metrics import precision_score, recall_score, f1_score
import os

from ultrasound_seg import TrainingConfig, load_config
from ultrasound_seg.models import build_model
from ultrasound_seg.data.transforms import build_transforms


class UltrasoundEvaluator:
    """超音波腫瘤分割評估器"""
    
    def __init__(self, config_path: str, checkpoint_path: str, task_type: str):
        """
        初始化評估器
        
        Args:
            config_path: 配置文件路徑
            checkpoint_path: 模型權重路徑
            task_type: 任務類型 ('multiclass', 'single_class', 'malignant_only', 'benign_only')
        """
        self.cfg = load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.task_type = task_type
        self.checkpoint_path = checkpoint_path
        
        # 從 checkpoint 路徑提取實驗名稱
        # 例如：checkpoints/ultrasound_multiclass_unet_resnet50/best.pth
        # 提取：ultrasound_multiclass_unet_resnet50
        checkpoint_path_obj = Path(checkpoint_path)
        # 獲取父目錄名稱（通常是實驗名稱）
        checkpoint_name = checkpoint_path_obj.parent.name
        # 如果父目錄是 "checkpoints"，則取上一層目錄名
        if checkpoint_name == "checkpoints":
            checkpoint_name = checkpoint_path_obj.parent.parent.name if checkpoint_path_obj.parent.parent.name else checkpoint_path_obj.stem
        # 如果還是空，使用文件名（不含擴展名）
        if not checkpoint_name or checkpoint_name == "":
            checkpoint_name = checkpoint_path_obj.stem
        self.experiment_name = checkpoint_name
        
        # 載入模型
        self.model = build_model(self.cfg.model, self.cfg.dataset.num_classes)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        
        # 數據預處理
        self.transform = build_transforms(self.cfg.augmentations, is_train=False)
        
        # 任務特定設置
        self._setup_task_config()
        
        print(f"[OK] Model loaded: {checkpoint_path}")
        print(f"[INFO] Device: {self.device}")
        print(f"[INFO] Task type: {task_type}")
        print(f"[INFO] Expected classes: {self.class_names}")
    
    def _setup_task_config(self):
        """根據任務類型設置配置"""
        if self.task_type == "multiclass":
            self.class_names = {0: "Background", 1: "Benign", 2: "Malignant"}
            self.class_colors = {0: (0, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255)}  # BGR
            self.eval_classes = [1, 2]  # 評估良性和惡性
            
        elif self.task_type == "single_class":
            # 假設是二分類：背景 vs 腫瘤
            self.class_names = {0: "Background", 1: "Tumor"}
            self.class_colors = {0: (0, 0, 0), 1: (0, 255, 255)}  # BGR: 黃色表示腫瘤
            self.eval_classes = [1]
            
        elif self.task_type == "malignant_only":
            self.class_names = {0: "Background", 1: "Malignant"}
            self.class_colors = {0: (0, 0, 0), 1: (0, 0, 255)}  # BGR: 紅色
            self.eval_classes = [1]
            
        elif self.task_type == "benign_only":
            self.class_names = {0: "Background", 1: "Benign"}
            self.class_colors = {0: (0, 0, 0), 1: (0, 255, 0)}  # BGR: 綠色
            self.eval_classes = [1]
            
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")
    
    def _load_test_data(self, test_dir: str) -> List[Tuple[str, str, str]]:
        """
        載入測試數據
        
        Returns:
            List of (image_path, benign_mask_path, malignant_mask_path)
        """
        test_path = Path(test_dir)
        
        # 檢查目錄結構
        benign_img_dir = test_path / "benign_images"
        benign_mask_dir = test_path / "benign_masks"
        malignant_img_dir = test_path / "malignant_images"
        malignant_mask_dir = test_path / "malignant_masks"
        mixed_img_dir = test_path / "mixed_images"
        mixed_mask_dir = test_path / "mixed_masks"
        
        data_pairs = []
        
        # 收集良性數據
        if benign_img_dir.exists() and benign_mask_dir.exists():
            for img_file in benign_img_dir.glob("*.png"):
                mask_file = benign_mask_dir / img_file.name
                if mask_file.exists():
                    data_pairs.append((str(img_file), str(mask_file), None, "benign"))
        
        # 收集惡性數據
        if malignant_img_dir.exists() and malignant_mask_dir.exists():
            for img_file in malignant_img_dir.glob("*.png"):
                mask_file = malignant_mask_dir / img_file.name
                if mask_file.exists():
                    data_pairs.append((str(img_file), None, str(mask_file), "malignant"))
        
        # 收集混合數據（如果存在）
        if mixed_img_dir.exists() and mixed_mask_dir.exists():
            for img_file in mixed_img_dir.glob("*.png"):
                mask_file = mixed_mask_dir / img_file.name
                if mask_file.exists():
                    # 根據文件名判斷類型
                    if "benign" in img_file.name.lower():
                        data_pairs.append((str(img_file), str(mask_file), None, "benign"))
                    elif "malignant" in img_file.name.lower():
                        data_pairs.append((str(img_file), None, str(mask_file), "malignant"))
        
        print(f"[INFO] Found {len(data_pairs)} test samples")
        return data_pairs
    
    def _prepare_gt_mask(self, benign_mask_path: Optional[str], malignant_mask_path: Optional[str], 
                        image_shape: Tuple[int, int]) -> np.ndarray:
        """
        根據任務類型準備真實標籤遮罩
        
        Args:
            benign_mask_path: 良性遮罩路徑
            malignant_mask_path: 惡性遮罩路徑
            image_shape: 圖像尺寸 (H, W)
            
        Returns:
            準備好的真實標籤遮罩
        """
        gt_mask = np.zeros(image_shape, dtype=np.uint8)
        
        if self.task_type == "multiclass":
            # 多類別：背景(0), 良性(1), 惡性(2)
            if benign_mask_path and os.path.exists(benign_mask_path):
                benign_mask = cv2.imread(benign_mask_path, cv2.IMREAD_GRAYSCALE)
                if benign_mask is not None:
                    benign_mask = cv2.resize(benign_mask, (image_shape[1], image_shape[0]))
                    gt_mask[benign_mask > 127] = 1
            
            if malignant_mask_path and os.path.exists(malignant_mask_path):
                malignant_mask = cv2.imread(malignant_mask_path, cv2.IMREAD_GRAYSCALE)
                if malignant_mask is not None:
                    malignant_mask = cv2.resize(malignant_mask, (image_shape[1], image_shape[0]))
                    gt_mask[malignant_mask > 127] = 2
                    
        elif self.task_type == "single_class":
            # 單類別：背景(0), 腫瘤(1) - 合併良性和惡性
            if benign_mask_path and os.path.exists(benign_mask_path):
                benign_mask = cv2.imread(benign_mask_path, cv2.IMREAD_GRAYSCALE)
                if benign_mask is not None:
                    benign_mask = cv2.resize(benign_mask, (image_shape[1], image_shape[0]))
                    gt_mask[benign_mask > 127] = 1
            
            if malignant_mask_path and os.path.exists(malignant_mask_path):
                malignant_mask = cv2.imread(malignant_mask_path, cv2.IMREAD_GRAYSCALE)
                if malignant_mask is not None:
                    malignant_mask = cv2.resize(malignant_mask, (image_shape[1], image_shape[0]))
                    gt_mask[malignant_mask > 127] = 1
                    
        elif self.task_type == "malignant_only":
            # 只有惡性：背景(0), 惡性(1)，良性變成背景
            if malignant_mask_path and os.path.exists(malignant_mask_path):
                malignant_mask = cv2.imread(malignant_mask_path, cv2.IMREAD_GRAYSCALE)
                if malignant_mask is not None:
                    malignant_mask = cv2.resize(malignant_mask, (image_shape[1], image_shape[0]))
                    gt_mask[malignant_mask > 127] = 1
                    
        elif self.task_type == "benign_only":
            # 只有良性：背景(0), 良性(1)，惡性變成背景
            if benign_mask_path and os.path.exists(benign_mask_path):
                benign_mask = cv2.imread(benign_mask_path, cv2.IMREAD_GRAYSCALE)
                if benign_mask is not None:
                    benign_mask = cv2.resize(benign_mask, (image_shape[1], image_shape[0]))
                    gt_mask[benign_mask > 127] = 1
        
        return gt_mask
    
    def predict_single_image(self, image_path: str) -> np.ndarray:
        """預測單張圖像"""
        # 載入圖像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 預測
        augmented = self.transform(image=original_image)
        input_tensor = augmented['image'].unsqueeze(0).to(self.device).float()
        
        with torch.no_grad():
            output = self.model(input_tensor)
            if isinstance(output, tuple):  # PSPNet 返回 (main_output, aux_output)
                output = output[0]
            prediction_prob = F.softmax(output, dim=1)
        
        # 轉換為類別預測
        prediction = torch.argmax(prediction_prob, dim=1).squeeze().cpu().numpy()
        
        return prediction
    
    def calculate_metrics(self, prediction: np.ndarray, ground_truth: np.ndarray) -> Dict:
        """計算評估指標"""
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
        
        metrics = {}
        
        # 整體準確率
        metrics['overall_accuracy'] = np.mean(pred_flat == gt_flat)
        
        # 各類別指標
        for class_id in self.eval_classes:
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
            else:
                # 如果該類別不存在，設為 NaN 或 0
                metrics[f'{class_name}_iou'] = 0.0
                metrics[f'{class_name}_dice'] = 0.0
                metrics[f'{class_name}_precision'] = 0.0
                metrics[f'{class_name}_recall'] = 0.0
                metrics[f'{class_name}_f1'] = 0.0
        
        return metrics
    
    def create_comparison_visualization(self, original_image: np.ndarray, prediction: np.ndarray, 
                                     ground_truth: np.ndarray, metrics: Dict, 
                                     filename: str, save_path: str, tumor_type: str):
        """
        創建對比可視化：原圖、預測、GT、重疊圖，包含 GT 和 Prediction 的重疊對比
        """
        # 使用 GridSpec 來控制布局，增加圖片間距和右側空間用於顯示指標
        fig = plt.figure(figsize=(22, 13))
        gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.6], 
                     height_ratios=[1, 1], hspace=0.4, wspace=0.4, 
                     left=0.05, right=0.92, top=0.95, bottom=0.05)
        
        # 創建子圖
        axes = [
            [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])],
            [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
        ]
        metrics_ax = fig.add_subplot(gs[:, 3])  # 右側用於顯示指標
        
        # 原始圖像
        axes[0][0].imshow(original_image)
        axes[0][0].set_title("Original Image", fontsize=14)
        axes[0][0].axis('off')
        
        # 預測結果
        pred_colored = self._create_colored_mask(prediction)
        axes[0][1].imshow(pred_colored)
        axes[0][1].set_title("Prediction", fontsize=14)
        axes[0][1].axis('off')
        
        # 真實標籤
        gt_colored = self._create_colored_mask(ground_truth)
        axes[0][2].imshow(gt_colored)
        axes[0][2].set_title("Ground Truth", fontsize=14)
        axes[0][2].axis('off')
        
        # 預測重疊
        pred_overlay = self._create_overlay(original_image, prediction, alpha=0.4)
        axes[1][0].imshow(pred_overlay)
        axes[1][0].set_title("Prediction Overlay", fontsize=14)
        axes[1][0].axis('off')
        
        # GT 重疊
        gt_overlay = self._create_overlay(original_image, ground_truth, alpha=0.4)
        axes[1][1].imshow(gt_overlay)
        axes[1][1].set_title("Ground Truth Overlay", fontsize=14)
        axes[1][1].axis('off')
        
        # GT 和 Prediction 重疊對比（不同顏色）
        overlap_comparison = self._create_overlap_comparison(original_image, prediction, ground_truth)
        axes[1][2].imshow(overlap_comparison)
        axes[1][2].set_title("GT vs Prediction Overlap", fontsize=14)
        axes[1][2].axis('off')
        
        # 在右側顯示指標文本（不遮挡圖片）
        metrics_ax.axis('off')
        metrics_text = f"File: {filename}\n"
        metrics_text += f"Type: {tumor_type.capitalize()}\n"
        metrics_text += "-" * 30 + "\n\n"
        
        # 根據腫瘤類型只顯示相關指標
        if tumor_type == 'benign':
            if 'benign_iou' in metrics:
                metrics_text += "Benign Metrics:\n"
                metrics_text += f"IoU:       {metrics['benign_iou']:.4f}\n"
                metrics_text += f"Dice:      {metrics['benign_dice']:.4f}\n"
                metrics_text += f"Precision: {metrics['benign_precision']:.4f}\n"
                metrics_text += f"Recall:    {metrics['benign_recall']:.4f}\n"
                metrics_text += f"F1:        {metrics['benign_f1']:.4f}\n"
        elif tumor_type == 'malignant':
            if 'malignant_iou' in metrics:
                metrics_text += "Malignant Metrics:\n"
                metrics_text += f"IoU:       {metrics['malignant_iou']:.4f}\n"
                metrics_text += f"Dice:      {metrics['malignant_dice']:.4f}\n"
                metrics_text += f"Precision: {metrics['malignant_precision']:.4f}\n"
                metrics_text += f"Recall:    {metrics['malignant_recall']:.4f}\n"
                metrics_text += f"F1:        {metrics['malignant_f1']:.4f}\n"
        
        metrics_text += "\n" + "-" * 30 + "\n"
        metrics_text += f"Overall Accuracy:\n{metrics['overall_accuracy']:.4f}"
        
        # 在右側軸上顯示文本
        metrics_ax.text(0.1, 0.95, metrics_text, transform=metrics_ax.transAxes,
                       fontsize=11, fontfamily='monospace', verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.9))
        
        # 添加圖例
        legend_elements = []
        for class_id, color in self.class_colors.items():
            if class_id == 0:
                continue
            color_rgb = np.array(color[::-1]) / 255.0  # BGR->RGB, 歸一化
            legend_elements.append(
                patches.Patch(color=color_rgb, label=self.class_names[class_id])
            )
        
        if legend_elements:
            axes[0][1].legend(handles=legend_elements, loc='upper right')
            # 重疊對比圖的圖例 (RGB normalized)
            axes[1][2].legend(handles=[
                patches.Patch(color=(0, 1, 0), label='GT Only'),
                patches.Patch(color=(1, 0, 0), label='Prediction Only'),
                patches.Patch(color=(1, 1, 0), label='Overlap')
            ], loc='upper right')
        
        plt.suptitle(f"Evaluation Results: {filename}", fontsize=16, y=0.99)
        plt.tight_layout(rect=[0, 0, 0.92, 0.95])  # 右側留空間給指標，上留空間給標題
        
        # 保存
        try:
            # 確保目錄存在
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white', format='png')
            plt.close('all')  # 關閉所有圖形以釋放內存
        except Exception as e:
            plt.close('all')
            raise RuntimeError(f"Failed to save figure to {save_path}: {e}")
    
    def _create_overlap_comparison(self, image: np.ndarray, prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
        """創建 GT 和 Prediction 的重疊對比圖（不同顏色顯示）"""
        # 確保尺寸匹配
        if prediction.shape != image.shape[:2]:
            prediction = cv2.resize(
                prediction.astype(np.uint8), 
                (image.shape[1], image.shape[0]), 
                interpolation=cv2.INTER_NEAREST
            )
        if ground_truth.shape != image.shape[:2]:
            ground_truth = cv2.resize(
                ground_truth.astype(np.uint8), 
                (image.shape[1], image.shape[0]), 
                interpolation=cv2.INTER_NEAREST
            )
        
        # 創建重疊圖像：GT用綠色，Prediction用紅色，重疊用黃色
        overlap = image.copy().astype(np.float32)
        
        # 只考慮腫瘤區域（忽略背景）
        gt_tumor = (ground_truth > 0).astype(np.uint8)
        pred_tumor = (prediction > 0).astype(np.uint8)
        
        # GT Only (綠色) - 只在 GT 有但 Prediction 沒有的地方
        gt_only = np.logical_and(gt_tumor == 1, pred_tumor == 0)
        if gt_only.any():
            overlap[gt_only] = overlap[gt_only] * 0.5 + np.array([0, 255, 0], dtype=np.float32) * 0.5
        
        # Prediction Only (紅色) - 只在 Prediction 有但 GT 沒有的地方
        pred_only = np.logical_and(pred_tumor == 1, gt_tumor == 0)
        if pred_only.any():
            overlap[pred_only] = overlap[pred_only] * 0.5 + np.array([255, 0, 0], dtype=np.float32) * 0.5
        
        # Overlap (黃色) - 兩者都有
        both = np.logical_and(gt_tumor == 1, pred_tumor == 1)
        if both.any():
            overlap[both] = overlap[both] * 0.5 + np.array([255, 255, 0], dtype=np.float32) * 0.5
        
        return overlap.astype(np.uint8)
    
    def _create_colored_mask(self, mask: np.ndarray) -> np.ndarray:
        """創建彩色遮罩"""
        colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
        
        for class_id, color in self.class_colors.items():
            colored_mask[mask == class_id] = color[::-1]  # BGR->RGB
        
        return colored_mask
    
    def _create_overlay(self, image: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """創建遮罩覆蓋圖像"""
        # 確保尺寸匹配
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8), 
                (image.shape[1], image.shape[0]), 
                interpolation=cv2.INTER_NEAREST
            )
        
        # 創建彩色遮罩
        colored_mask = self._create_colored_mask(mask)
        
        # 創建覆蓋圖像
        overlay = image.copy()
        
        # 只在有預測的地方應用遮罩
        mask_area = mask > 0
        overlay[mask_area] = (
            (1 - alpha) * image[mask_area] + 
            alpha * colored_mask[mask_area]
        ).astype(np.uint8)
        
        return overlay
    
    def evaluate_all(self, test_dir: str, output_dir: str):
        """評估所有測試數據"""
        # 根據 checkpoint 名稱創建輸出目錄結構
        base_output_path = Path("results")
        experiment_output_path = base_output_path / self.experiment_name
        images_output_path = experiment_output_path / "predict_images"
        csv_output_path = experiment_output_path / "predict_csv"
        
        # 創建所有必要的目錄
        images_output_path.mkdir(parents=True, exist_ok=True)
        csv_output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"[INFO] Output directory: {experiment_output_path}")
        print(f"[INFO] Images will be saved to: {images_output_path}")
        print(f"[INFO] CSV files will be saved to: {csv_output_path}")
        
        # 載入測試數據
        test_data = self._load_test_data(test_dir)
        
        if not test_data:
            print("[ERROR] No test data found!")
            return
        
        # 評估每張圖像
        all_metrics = []
        saved_images_count = 0
        
        for img_path, benign_mask_path, malignant_mask_path, tumor_type in tqdm(test_data, desc="Evaluating"):
            try:
                # 載入圖像
                image = cv2.imread(img_path)
                original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # 預測
                prediction = self.predict_single_image(img_path)
                
                # 準備真實標籤
                gt_mask = self._prepare_gt_mask(benign_mask_path, malignant_mask_path, original_image.shape[:2])
                
                # 計算指標
                metrics = self.calculate_metrics(prediction, gt_mask)
                
                # 添加文件信息
                filename = Path(img_path).name
                metrics['filename'] = filename
                metrics['tumor_type'] = tumor_type
                all_metrics.append(metrics)
                
                # 創建可視化（保存到 predict_images 文件夾）
                viz_path = images_output_path / f"{Path(filename).stem}_comparison.png"
                try:
                    self.create_comparison_visualization(
                        original_image, prediction, gt_mask, metrics, filename, str(viz_path), tumor_type
                    )
                    # 確認圖片已保存
                    if viz_path.exists():
                        saved_images_count += 1
                        if len(all_metrics) % 10 == 0:  # 每10張打印一次進度
                            print(f"[INFO] Saved {saved_images_count}/{len(all_metrics)} images so far...")
                    else:
                        print(f"[WARNING] Image was not saved: {viz_path}")
                except Exception as img_error:
                    print(f"[ERROR] Failed to save image {viz_path}: {img_error}")
                    import traceback
                    traceback.print_exc()
                
            except Exception as e:
                print(f"[ERROR] Failed to process {img_path}: {e}")
                import traceback
                traceback.print_exc()
        
        # 保存詳細結果（保存到 predict_csv 文件夾）
        self._save_detailed_results(all_metrics, csv_output_path / "detailed_results.csv")
        
        # 保存平均結果（保存到 predict_csv 文件夾）
        self._save_average_results(all_metrics, csv_output_path / "average_results.csv")
        
        print(f"\n[SUCCESS] Evaluation completed!")
        print(f"[SUCCESS] Processed {len(all_metrics)} images")
        print(f"[SUCCESS] Saved {saved_images_count} comparison images")
        print(f"[SUCCESS] Results saved to: {experiment_output_path}")
        print(f"[SUCCESS] Images: {images_output_path}")
        print(f"[SUCCESS] CSV files: {csv_output_path}")
    
    def _save_detailed_results(self, metrics_list: List[Dict], save_path: Path):
        """保存詳細結果到 CSV - 根據腫瘤類型只顯示相關指標"""
        if not metrics_list:
            return
        
        # 先收集所有可能的字段名（從所有樣本中）
        all_possible_fields = set()
        for metrics in metrics_list:
            all_possible_fields.update(metrics.keys())
        
        # 確定需要保留的指標字段（benign 和 malignant）
        benign_fields = sorted([k for k in all_possible_fields if k.startswith('benign_')])
        malignant_fields = sorted([k for k in all_possible_fields if k.startswith('malignant_')])
        
        # 根據 tumor_type 過濾指標
        filtered_metrics = []
        
        for metrics in metrics_list:
            tumor_type = metrics.get('tumor_type', 'unknown')
            filtered_entry = {
                'filename': metrics.get('filename', ''),
                'tumor_type': tumor_type,
                'overall_accuracy': metrics.get('overall_accuracy', 0.0)
            }
            
            # 根據腫瘤類型添加相關指標
            if tumor_type == 'benign':
                # benign 樣本：只有 benign 指標，malignant 字段留空
                for key in benign_fields:
                    filtered_entry[key] = metrics.get(key, 0.0)
                for key in malignant_fields:
                    filtered_entry[key] = ''  # 留空，不顯示
            elif tumor_type == 'malignant':
                # malignant 樣本：只有 malignant 指標，benign 字段留空
                for key in benign_fields:
                    filtered_entry[key] = ''  # 留空，不顯示
                for key in malignant_fields:
                    filtered_entry[key] = metrics.get(key, 0.0)
            else:
                # 如果是其他類型，保留所有指標
                for key in benign_fields + malignant_fields:
                    filtered_entry[key] = metrics.get(key, 0.0)
            
            filtered_metrics.append(filtered_entry)
        
        # 構建完整的 fieldnames 列表（保持順序）
        fieldnames = ['filename', 'tumor_type', 'overall_accuracy']
        fieldnames.extend(benign_fields)
        fieldnames.extend(malignant_fields)
        
        with open(save_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(filtered_metrics)
        
        print(f"[INFO] Detailed results saved: {save_path}")
    
    def _print_average_results(self, results: Dict):
        """在終端詳細打印所有平均指標"""
        print("\n" + "="*70)
        print("AVERAGE RESULTS - 平均評估結果")
        print("="*70)
        
        # Overall 指標
        print("\n[OVERALL - 整體平均]")
        print("-" * 70)
        if 'overall_overall_accuracy' in results:
            print(f"  Overall Accuracy:        {results['overall_overall_accuracy']:.4f}")
        
        # Overall Benign 指標
        benign_overall_keys = [k for k in results.keys() if k.startswith('overall_benign_')]
        if benign_overall_keys:
            print(f"\n  Benign Metrics (Overall):")
            for key in sorted(benign_overall_keys):
                metric_name = key.replace('overall_benign_', '').upper()
                print(f"    {metric_name:20s}: {results[key]:.4f}")
        
        # Overall Malignant 指標
        malignant_overall_keys = [k for k in results.keys() if k.startswith('overall_malignant_')]
        if malignant_overall_keys:
            print(f"\n  Malignant Metrics (Overall):")
            for key in sorted(malignant_overall_keys):
                metric_name = key.replace('overall_malignant_', '').upper()
                print(f"    {metric_name:20s}: {results[key]:.4f}")
        
        # Benign Only 指標
        benign_only_keys = [k for k in results.keys() if k.startswith('benign_only_')]
        if benign_only_keys:
            print(f"\n[BENIGN ONLY - 僅良性樣本]")
            print("-" * 70)
            for key in sorted(benign_only_keys):
                if key == 'benign_only_overall_accuracy':
                    print(f"  Overall Accuracy:        {results[key]:.4f}")
                else:
                    metric_name = key.replace('benign_only_benign_', '').upper()
                    if 'benign_' in metric_name:
                        metric_name = metric_name.replace('BENIGN_', '')
                    print(f"  {metric_name:20s}: {results[key]:.4f}")
        
        # Malignant Only 指標
        malignant_only_keys = [k for k in results.keys() if k.startswith('malignant_only_')]
        if malignant_only_keys:
            print(f"\n[MALIGNANT ONLY - 僅惡性樣本]")
            print("-" * 70)
            for key in sorted(malignant_only_keys):
                if key == 'malignant_only_overall_accuracy':
                    print(f"  Overall Accuracy:        {results[key]:.4f}")
                else:
                    metric_name = key.replace('malignant_only_malignant_', '').upper()
                    if 'malignant_' in metric_name:
                        metric_name = metric_name.replace('MALIGNANT_', '')
                    print(f"  {metric_name:20s}: {results[key]:.4f}")
        
        # 重點指標總結
        print("\n" + "="*70)
        print("KEY METRICS SUMMARY - 重點指標總結")
        print("="*70)
        
        if 'benign_only_benign_iou' in results:
            print(f"  Benign IoU:    {results['benign_only_benign_iou']:.4f}")
        if 'benign_only_benign_dice' in results:
            print(f"  Benign Dice:   {results['benign_only_benign_dice']:.4f}")
        if 'malignant_only_malignant_iou' in results:
            print(f"  Malignant IoU: {results['malignant_only_malignant_iou']:.4f}")
        if 'malignant_only_malignant_dice' in results:
            print(f"  Malignant Dice: {results['malignant_only_malignant_dice']:.4f}")
        
        print("="*70 + "\n")
    
    def _save_average_results(self, metrics_list: List[Dict], save_path: Path):
        """計算並保存平均結果 - 列式格式（column format）"""
        if not metrics_list:
            return
        
        # 獲取所有可能的指標字段
        all_possible_fields = set()
        for metrics in metrics_list:
            all_possible_fields.update(metrics.keys())
        
        benign_fields = sorted([k for k in all_possible_fields if k.startswith('benign_')])
        malignant_fields = sorted([k for k in all_possible_fields if k.startswith('malignant_')])
        
        # 分離 benign 和 malignant 樣本
        benign_samples = [m for m in metrics_list if m.get('tumor_type') == 'benign']
        malignant_samples = [m for m in metrics_list if m.get('tumor_type') == 'malignant']
        
        # 構建結果字典
        results = {}
        
        # Overall (所有樣本的平均 - 把所有種類都加起來平均)
        results['overall_overall_accuracy'] = np.mean([m.get('overall_accuracy', 0) for m in metrics_list])
        
        # 整體平均：所有 benign 指標的平均（只計算 benign 樣本中有值的）
        for key in benign_fields:
            values = [m.get(key, 0) for m in benign_samples if isinstance(m.get(key), (int, float)) and m.get(key, 0) > 0]
            if values:
                results[f'overall_{key}'] = np.mean(values)
        
        # 整體平均：所有 malignant 指標的平均（只計算 malignant 樣本中有值的）
        for key in malignant_fields:
            values = [m.get(key, 0) for m in malignant_samples if isinstance(m.get(key), (int, float)) and m.get(key, 0) > 0]
            if values:
                results[f'overall_{key}'] = np.mean(values)
        
        # Benign Only (只計算 benign 樣本)
        if benign_samples:
            results['benign_only_overall_accuracy'] = np.mean([m.get('overall_accuracy', 0) for m in benign_samples])
            for key in benign_fields:
                values = [m.get(key, 0) for m in benign_samples if isinstance(m.get(key), (int, float))]
                if values:
                    results[f'benign_only_{key}'] = np.mean(values)
        
        # Malignant Only (只計算 malignant 樣本)
        if malignant_samples:
            results['malignant_only_overall_accuracy'] = np.mean([m.get('overall_accuracy', 0) for m in malignant_samples])
            for key in malignant_fields:
                values = [m.get(key, 0) for m in malignant_samples if isinstance(m.get(key), (int, float))]
                if values:
                    results[f'malignant_only_{key}'] = np.mean(values)
        
        # 保存為列式 CSV (一行數據，多列)
        with open(save_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = sorted(results.keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(results)
        
        print(f"[INFO] Average results saved: {save_path}")
        
        # 詳細打印所有平均指標
        self._print_average_results(results)


def main():
    parser = argparse.ArgumentParser(description="Ultrasound Tumor Segmentation Evaluation")
    parser.add_argument("--config", type=str, required=True, help="配置文件路徑")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型權重路徑")
    parser.add_argument("--task_type", type=str, required=True, 
                       choices=['multiclass', 'single_class', 'malignant_only', 'benign_only'],
                       help="任務類型")
    parser.add_argument("--test_dir", type=str, default="data/test", help="測試數據目錄")
    parser.add_argument("--output_dir", type=str, default="results", help="輸出目錄（固定為 results）")
    
    args = parser.parse_args()
    
    # 檢查輸入
    if not Path(args.test_dir).exists():
        print(f"[ERROR] Test directory does not exist: {args.test_dir}")
        return
    
    if not Path(args.checkpoint).exists():
        print(f"[ERROR] Checkpoint does not exist: {args.checkpoint}")
        return
    
    # 創建評估器
    evaluator = UltrasoundEvaluator(args.config, args.checkpoint, args.task_type)
    
    # 運行評估（輸出固定為 results 目錄）
    evaluator.evaluate_all(args.test_dir, "results")


if __name__ == "__main__":
    main()