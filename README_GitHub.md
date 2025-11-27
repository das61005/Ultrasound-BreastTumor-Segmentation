# 🏥 Ultrasound Tumor Segmentation

基於 PyTorch 的超音波腫瘤分割工具包，支援 UNet、PSPNet 和 SAM 模型的多類別語義分割。

## 🚀 快速開始

### 安裝依賴

```bash
pip install -r requirements.txt
```

### 下載預訓練權重

**SAM 模型權重**（必需）：
```bash
# 創建 checkpoints 目錄
mkdir -p checkpoints/sam

# 下載 SAM ViT-B 權重（約 375MB）
wget -O checkpoints/sam/sam_vit_b_01ec64.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# 或下載 SAM ViT-L 權重（約 2.4GB，可選）
wget -O checkpoints/sam/sam_vit_l_0b3195.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
```

### 準備數據集

將數據按以下結構組織：

```
data/
├── train/
│   ├── benign_images/     # 良性腫瘤圖像
│   ├── benign_masks/      # 良性腫瘤遮罩
│   ├── malignant_images/  # 惡性腫瘤圖像
│   └── malignant_masks/   # 惡性腫瘤遮罩
└── validation/
    ├── benign_images/
    ├── benign_masks/
    ├── malignant_images/
    └── malignant_masks/
```

## 🎯 訓練模型

### 多類別分割（推薦）

```bash
# UNet 快速訓練（約 1 小時，88-90% IoU）
python train_multiclass.py --config configs/multiclass_unet_fast.yaml

# SAM 高精度訓練（約 20 小時，92-94% IoU）
python train_multiclass.py --config configs/multiclass_sam_fast.yaml

# 快速訓練腳本
python quick_train_fast.py --model unet    # 快速
python quick_train_fast.py --model sam     # 高精度
```

### 單類別分割

```bash
# 只訓練惡性腫瘤檢測
python train_singleclass_selective.py \
  --config configs/singleclass_selective.yaml \
  --target malignant

# 只訓練良性腫瘤檢測
python train_singleclass_selective.py \
  --config configs/singleclass_selective.yaml \
  --target benign
```

## 📊 模型性能對比

| 模型 | 訓練時間 | IoU | Dice | 記憶體需求 |
|------|----------|-----|------|------------|
| UNet | 1 小時 | 88-90% | 93-95% | 4GB |
| PSPNet | 2 小時 | 89-91% | 94-96% | 6GB |
| SAM | 20 小時 | 92-94% | 95-97% | 8GB+ |

## 🔧 配置文件

- `configs/multiclass_unet_fast.yaml` - UNet 快速訓練
- `configs/multiclass_sam_fast.yaml` - SAM 優化訓練
- `configs/singleclass_selective.yaml` - 單類別訓練

## 📁 項目結構

```
ultrasound_seg/
├── models/          # 模型實現
│   ├── unet.py     # UNet 模型
│   ├── pspnet.py   # PSPNet 模型
│   └── sam.py      # SAM 適配器
├── data/           # 數據處理
├── trainer*.py     # 訓練器
├── losses.py       # 損失函數
└── metrics.py      # 評估指標
```

## 🎓 進階功能

### 恢復訓練

```bash
# 從最新 checkpoint 恢復
python train_multiclass.py --config configs/multiclass_sam_fast.yaml --resume latest

# 從指定 checkpoint 恢復
python train_multiclass.py --resume checkpoints/experiment_name/best.pth
```

### 監控訓練

```bash
# 啟動 TensorBoard
tensorboard --logdir logs/

# 檢查訓練進度
python check_training_progress.py
```

## 📋 系統需求

- **GPU**: NVIDIA RTX 3060 (12GB) 或更高
- **RAM**: 16GB+
- **存儲**: 20GB+ 可用空間
- **Python**: 3.8+
- **CUDA**: 11.0+

## 🔗 相關資源

- [SAM 官方論文](https://arxiv.org/abs/2304.02643)
- [Segment Anything 項目](https://github.com/facebookresearch/segment-anything)
- [Albumentations 文檔](https://albumentations.ai/)

## 📝 注意事項

1. **數據集不包含在此倉庫中** - 請自行準備數據
2. **預訓練權重需要單獨下載** - 見上方安裝說明
3. **訓練日誌和 checkpoint 不會上傳** - 本地保存
4. **建議使用 GPU 訓練** - CPU 訓練會非常慢

## 🤝 貢獻

歡迎提交 Issue 和 Pull Request！

## 📄 許可證

MIT License
