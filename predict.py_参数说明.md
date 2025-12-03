# predict.py 参数说明文档

## 📋 概述

`predict.py` 是用于超音波腫瘤分割模型預測和評估的腳本。它支持多種任務類型，生成詳細的可視化對比圖和評估指標 CSV 文件。

---

## 🚀 命令行参数（Command Line Arguments）

### 必需参数

#### 1. `--config` (必需)
- **类型**: `str`
- **说明**: 訓練時使用的配置文件路徑
- **示例**: `--config configs/multiclass_unet_improved.yaml`
- **用途**: 
  - 載入模型的配置信息（模型架構、數據預處理參數等）
  - 確保預測時使用的配置與訓練時一致
- **注意**: 配置文件必須與訓練時使用的配置文件相同或兼容

#### 2. `--checkpoint` (必需)
- **类型**: `str`
- **说明**: 模型權重文件的路徑
- **示例**: 
  - `--checkpoint checkpoints/ultrasound_multiclass_unet_resnet50/best.pth`
  - `--checkpoint checkpoints/ultrasound_multiclass_unet_resnet50/latest.pth`
- **用途**: 載入訓練好的模型權重用於預測
- **注意**: 
  - 可以是 `best.pth`（最佳模型）或 `latest.pth`（最新模型）
  - 路徑會被用來提取實驗名稱，用於組織輸出文件夾

#### 3. `--task_type` (必需)
- **类型**: `str`
- **可选值**: `'multiclass'`, `'single_class'`, `'malignant_only'`, `'benign_only'`
- **说明**: 指定評估任務類型，決定如何處理和顯示結果

**各任務類型詳解**：

##### `multiclass`
- **說明**: 多類別分割任務
- **類別映射**: 背景(0), 良性(1), 惡性(2)
- **評估對象**: 同時評估良性和惡性腫瘤
- **適用場景**: 使用多類別模型（3個類別）進行預測
- **顏色標記**: 
  - 背景: 黑色
  - 良性: 綠色
  - 惡性: 紅色

##### `single_class`
- **說明**: 單類別分割任務（二分類）
- **類別映射**: 背景(0), 腫瘤(1)
- **評估對象**: 將良性和惡性合併為單一"腫瘤"類別
- **適用場景**: 只關心是否檢測到腫瘤，不區分類型
- **顏色標記**: 
  - 背景: 黑色
  - 腫瘤: 黃色

##### `malignant_only`
- **說明**: 只評估惡性腫瘤
- **類別映射**: 背景(0), 惡性(1)
- **評估對象**: 僅評估惡性腫瘤，良性被視為背景
- **適用場景**: 
  - 使用專門針對惡性腫瘤訓練的模型
  - 或從多類別預測中提取惡性部分
- **顏色標記**: 
  - 背景: 黑色
  - 惡性: 紅色
- **數據處理**: 良性遮罩會被忽略，只使用惡性遮罩作為 Ground Truth

##### `benign_only`
- **說明**: 只評估良性腫瘤
- **類別映射**: 背景(0), 良性(1)
- **評估對象**: 僅評估良性腫瘤，惡性被視為背景
- **適用場景**: 
  - 使用專門針對良性腫瘤訓練的模型
  - 或從多類別預測中提取良性部分
- **顏色標記**: 
  - 背景: 黑色
  - 良性: 綠色
- **數據處理**: 惡性遮罩會被忽略，只使用良性遮罩作為 Ground Truth

### 可选参数

#### 4. `--test_dir` (可选)
- **类型**: `str`
- **默认值**: `"data/test"`
- **说明**: 測試數據的根目錄
- **示例**: `--test_dir data/test` 或 `--test_dir /path/to/test/data`
- **目錄結構要求**:
  ```
  test_dir/
  ├── benign_images/      # 良性圖像
  │   └── *.png
  ├── benign_masks/       # 良性遮罩
  │   └── *.png
  ├── malignant_images/   # 惡性圖像
  │   └── *.png
  └── malignant_masks/    # 惡性遮罩
      └── *.png
  ```
- **注意**: 圖像和遮罩文件名必須一一對應

#### 5. `--output_dir` (可选，但實際未使用)
- **类型**: `str`
- **默认值**: `"results"`
- **说明**: 輸出目錄（但實際上代碼中固定為 `"results"`）
- **注意**: 此參數在代碼中已被硬編碼為 `"results"`，修改此參數不會影響實際輸出位置

---

## 🔧 類方法參數

### `UltrasoundEvaluator.__init__()`

#### `config_path: str`
- **說明**: 配置文件路徑
- **用途**: 載入模型配置信息

#### `checkpoint_path: str`
- **說明**: 模型權重文件路徑
- **用途**: 載入模型權重

#### `task_type: str`
- **說明**: 任務類型（與命令行參數相同）
- **用途**: 設置類別映射、顏色方案和評估策略

### `UltrasoundEvaluator.evaluate_all()`

#### `test_dir: str`
- **說明**: 測試數據目錄
- **用途**: 指定要評估的測試數據位置

#### `output_dir: str`
- **說明**: 輸出目錄
- **用途**: 指定結果保存位置
- **實際使用**: 在代碼中此參數被忽略，輸出固定為 `"results"`

---

## 📂 輸出結構

無論輸入什麼，輸出都固定保存在 `results/` 目錄下：

```
results/
└── {experiment_name}/          # 從 checkpoint 路徑提取的實驗名稱
    ├── predict_images/         # 可視化對比圖
    │   └── {filename}_comparison.png
    └── predict_csv/            # CSV 評估結果
        ├── detailed_results.csv    # 每張圖像的詳細指標
        └── average_results.csv     # 所有圖像的平均指標
```

**實驗名稱提取規則**:
- 從 `checkpoint` 路徑中提取
- 例如：`checkpoints/ultrasound_multiclass_unet_resnet50/best.pth`
- 提取：`ultrasound_multiclass_unet_resnet50`

---

## 💡 使用示例

### 示例 1: 多類別評估
```bash
python predict.py \
  --config configs/multiclass_unet_improved.yaml \
  --checkpoint checkpoints/ultrasound_multiclass_unet_resnet50/best.pth \
  --task_type multiclass \
  --test_dir data/test
```

### 示例 2: 只評估惡性腫瘤
```bash
python predict.py \
  --config configs/multiclass_unet_improved.yaml \
  --checkpoint checkpoints/ultrasound_multiclass_unet_resnet50/best.pth \
  --task_type malignant_only \
  --test_dir data/test
```

### 示例 3: 單類別評估（二分類）
```bash
python predict.py \
  --config configs/singleclass_selective.yaml \
  --checkpoint checkpoints/malignant_mask_only_pspnet_resnet50/best.pth \
  --task_type single_class \
  --test_dir data/test
```

---

## ⚠️ 重要注意事項

1. **配置文件必須匹配**: 
   - `--config` 指定的配置文件必須與訓練時使用的配置一致
   - 特別是 `num_classes` 和模型架構必須匹配

2. **任務類型選擇**:
   - `multiclass`: 必須使用 3 類別模型
   - `single_class`: 可以使用 2 類別或 3 類別模型（會合併類別）
   - `malignant_only` / `benign_only`: 可以使用對應的單類別模型或從多類別模型提取

3. **測試數據結構**:
   - 必須按照要求的目錄結構組織
   - 圖像和遮罩文件名必須完全一致

4. **輸出目錄**:
   - 輸出固定為 `results/` 目錄
   - `--output_dir` 參數實際上不會生效（代碼中已硬編碼）

5. **指標計算**:
   - 根據 `task_type` 自動計算對應的評估指標
   - 只顯示與任務類型相關的指標

---

## 🔍 參數驗證

腳本會自動檢查：
- ✅ 測試目錄是否存在
- ✅ Checkpoint 文件是否存在
- ✅ 任務類型是否有效（必須是 4 個可選值之一）

如果任何檢查失敗，程序會打印錯誤信息並退出。

---

## 📊 輸出內容

### CSV 文件包含的指標

根據最近的修改，現在只包含以下指標：

1. **整體平均**: `precision`, `recall`, `iou`, `dice`, `f1`
2. **Benign Only**: `precision`, `recall`, `iou`, `dice`, `f1`
3. **Malignant Only**: `precision`, `recall`, `iou`, `dice`, `f1`

所有 `Overall Accuracy` 相關指標已被移除。

