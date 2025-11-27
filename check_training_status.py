"""檢查訓練狀態的腳本"""
import csv
import sys
from pathlib import Path

# 設置 UTF-8 編碼以支持 emoji
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

log_dir = "logs/ultrasound_multiclass_sam_vit_b_improved"
ckpt_dir = "checkpoints/ultrasound_multiclass_sam_vit_b_improved"

print("=" * 70)
print("SAM 多類別訓練狀態檢查")
print("=" * 70)

# 檢查 checkpoint
best_ckpt = Path(ckpt_dir) / "best.pth"
latest_ckpt = Path(ckpt_dir) / "latest.pth"

print(f"\n📂 Checkpoint 狀態:")
print(f"   best.pth 存在: {best_ckpt.exists()}")
print(f"   latest.pth 存在: {latest_ckpt.exists()}")

# 檢查訓練歷史
csv_file = Path(log_dir) / "training_history.csv"
if csv_file.exists():
    print(f"\n📊 訓練歷史:")
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if rows:
            print(f"   總共完成: {len(rows)} 個 epoch")
            last_row = rows[-1]
            print(f"   最後一個 epoch: {last_row.get('epoch', 'N/A')}")
            print(f"   最後訓練 Loss: {last_row.get('train_loss', 'N/A')}")
            print(f"   最後驗證 Loss: {last_row.get('val_loss', 'N/A')}")
            print(f"   最後訓練 IoU: {last_row.get('train_iou', 'N/A')}")
            print(f"   最後驗證 IoU: {last_row.get('val_iou', 'N/A')}")
        else:
            print("   ⚠️  CSV 文件為空")
else:
    print(f"\n⚠️  找不到訓練歷史文件: {csv_file}")

print("\n" + "=" * 70)
print("繼續訓練命令:")
print("=" * 70)
print("\npython train_multiclass.py --config configs/multiclass_sam.yaml --resume latest")
print("\n或者指定具體的 checkpoint 路徑:")
print("python train_multiclass.py --config configs/multiclass_sam.yaml --resume checkpoints/ultrasound_multiclass_sam_vit_b_improved/best.pth")
print("=" * 70)

