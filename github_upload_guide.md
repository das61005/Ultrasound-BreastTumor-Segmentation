# GitHub 上傳指南

## 文件大小分析

### ✅ 適合上傳到 GitHub (< 10MB)
- `ultrasound_seg/` - 核心代碼 (~2-5MB)
- `configs/` - 配置文件 (~50KB)
- `train_*.py` - 訓練腳本 (~100KB)
- `requirements.txt` - 依賴列表 (~1KB)
- `README.md` - 說明文檔 (~10KB)

### ❌ 不要上傳 (太大或不必要)
- `data/` - 數據集 (通常 GB 級別)
- `checkpoints/sam/` - SAM 預訓練權重 (375MB - 2.4GB)
- `checkpoints/*/best.pth` - 訓練好的模型 (100-500MB)
- `logs/` - 訓練日誌 (可能很大)
- `__pycache__/` - Python 快取

## 上傳前準備

### 1. 確保 .gitignore 正確配置
```bash
# 檢查 .gitignore 是否存在
ls -la .gitignore

# 如果不存在，使用我們創建的版本
```

### 2. 清理不必要的文件
```bash
# 刪除 Python 快取
find . -name "__pycache__" -type d -exec rm -rf {} +
find . -name "*.pyc" -delete

# 檢查大文件
find . -size +10M -type f
```

### 3. 測試代碼完整性
```bash
# 確保導入正常
python -c "from ultrasound_seg import TrainingConfig; print('Import OK')"
```

## GitHub 倉庫結構

上傳後的倉庫應該是這樣：

```
your-repo/
├── .gitignore                    # 忽略大文件
├── README.md                     # 項目說明
├── requirements.txt              # 依賴列表
├── setup.py                      # 安裝腳本（可選）
├── configs/                      # 配置文件
│   ├── multiclass_sam_fast.yaml
│   ├── multiclass_unet_fast.yaml
│   └── singleclass_selective.yaml
├── ultrasound_seg/               # 核心代碼
│   ├── __init__.py
│   ├── config.py
│   ├── trainer*.py
│   ├── losses.py
│   ├── metrics.py
│   ├── utils.py
│   ├── models/
│   └── data/
├── train_multiclass.py           # 訓練腳本
├── train_singleclass_selective.py
├── quick_train_fast.py
└── quick_finetune.py
```

## 用戶使用流程

用戶克隆倉庫後需要：

### 1. 安裝依賴
```bash
pip install -r requirements.txt
```

### 2. 下載預訓練權重
```bash
mkdir -p checkpoints/sam
wget -O checkpoints/sam/sam_vit_b_01ec64.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### 3. 準備數據
```bash
# 用戶需要自己準備數據集
mkdir -p data/train data/validation
# ... 放置圖像和遮罩
```

### 4. 開始訓練
```bash
python quick_train_fast.py --model unet
```

## 估算大小

- **純代碼**: ~5-10MB (適合 GitHub)
- **含權重**: ~400MB-2.5GB (太大，不適合)
- **含數據**: 可能 GB-TB 級別 (絕對不適合)

## 建議

1. **只上傳代碼和配置**
2. **在 README 中提供權重下載鏈接**
3. **提供數據集準備說明**
4. **使用 Git LFS 處理大文件**（如果必要）
5. **考慮使用 Hugging Face Hub 存放模型權重**
