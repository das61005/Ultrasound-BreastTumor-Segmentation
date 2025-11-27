"""分析訓練性能和提出改進建議"""
import csv
import sys
from pathlib import Path

# 設置 UTF-8 編碼以支持 emoji
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def analyze_training_performance():
    csv_file = "logs/ultrasound_multiclass_sam_vit_b_improved/training_history.csv"
    
    if not Path(csv_file).exists():
        print("❌ 找不到訓練歷史文件")
        return
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    if not rows:
        print("❌ 訓練歷史為空")
        return
    
    print("=" * 80)
    print("SAM 多類別分割性能分析")
    print("=" * 80)
    
    # 最終性能
    last_row = rows[-1]
    print(f"\n📊 最終性能 (Epoch {last_row['epoch']}):")
    print(f"   訓練 IoU: {float(last_row['train_iou']):.4f} ({float(last_row['train_iou'])*100:.2f}%)")
    print(f"   驗證 IoU: {float(last_row['val_iou']):.4f} ({float(last_row['val_iou'])*100:.2f}%)")
    print(f"   訓練 Dice: {float(last_row['train_dice']):.4f} ({float(last_row['train_dice'])*100:.2f}%)")
    print(f"   驗證 Dice: {float(last_row['val_dice']):.4f} ({float(last_row['val_dice'])*100:.2f}%)")
    print(f"   驗證 Loss: {float(last_row['val_loss']):.4f}")
    
    # 最後10個epoch的趨勢
    print(f"\n📈 最後10個epoch趨勢:")
    for r in rows[-10:]:
        epoch = r['epoch']
        train_iou = float(r['train_iou'])
        val_iou = float(r['val_iou'])
        val_loss = float(r['val_loss'])
        print(f"   Epoch {epoch:3s}: Train IoU={train_iou:.4f}, Val IoU={val_iou:.4f}, Val Loss={val_loss:.4f}")
    
    # 性能分析
    print(f"\n🔍 性能分析:")
    
    # 檢查過擬合
    final_train_iou = float(last_row['train_iou'])
    final_val_iou = float(last_row['val_iou'])
    overfitting_gap = final_train_iou - final_val_iou
    
    print(f"   過擬合程度: {overfitting_gap:.4f} ({overfitting_gap*100:.2f}%)")
    if overfitting_gap > 0.05:
        print("   ⚠️  存在明顯過擬合")
    elif overfitting_gap > 0.02:
        print("   ⚠️  輕微過擬合")
    else:
        print("   ✅ 過擬合控制良好")
    
    # 檢查收斂性
    recent_val_ious = [float(r['val_iou']) for r in rows[-20:]]
    if len(recent_val_ious) >= 10:
        improvement = recent_val_ious[-1] - recent_val_ious[-10]
        print(f"   最近10個epoch改善: {improvement:.4f} ({improvement*100:.2f}%)")
        if improvement < 0.001:
            print("   📊 模型可能已接近收斂")
        else:
            print("   📈 模型仍在改善中")
    
    print("\n" + "=" * 80)
    print("🚀 性能提升建議")
    print("=" * 80)
    
    # 根據當前性能給出建議
    current_val_iou = float(last_row['val_iou'])
    
    if current_val_iou < 0.85:
        print("\n1. 🎯 基礎改進 (當前 IoU < 85%)")
        print("   - 增加數據增強強度")
        print("   - 調整學習率策略")
        print("   - 嘗試不同的 loss 權重組合")
    elif current_val_iou < 0.90:
        print("\n1. 📈 中級改進 (當前 IoU 85-90%)")
        print("   - 使用更大的 SAM 模型 (vit_l)")
        print("   - 實施高級數據增強")
        print("   - 考慮 ensemble 方法")
    else:
        print("\n1. 🏆 高級優化 (當前 IoU > 90%)")
        print("   - 精細調整 SAM encoder")
        print("   - 使用 Test Time Augmentation (TTA)")
        print("   - 後處理優化")
    
    print("\n2. 🔧 具體改進策略:")
    
    # 數據增強建議
    print("\n   📸 數據增強改進:")
    print("   - 添加彈性變形 (ElasticTransform)")
    print("   - 增加亮度/對比度變化")
    print("   - 添加高斯噪聲和模糊")
    print("   - 使用 MixUp 或 CutMix")
    
    # 模型架構建議
    print("\n   🏗️  模型架構改進:")
    print("   - 解凍 SAM encoder 進行微調")
    print("   - 使用更大的 SAM 模型 (vit_l)")
    print("   - 添加多尺度預測")
    print("   - 實施深度監督")
    
    # 訓練策略建議
    print("\n   🎓 訓練策略改進:")
    print("   - 使用 Warm-up + Cosine 學習率")
    print("   - 實施漸進式解凍")
    print("   - 使用 SWA (Stochastic Weight Averaging)")
    print("   - 增加訓練輪數")
    
    # Loss 函數建議
    print("\n   📉 Loss 函數改進:")
    print("   - 嘗試 Tversky Loss")
    print("   - 使用 Boundary Loss")
    print("   - 實施 Online Hard Example Mining")
    print("   - 調整 Focal Loss gamma 值")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    analyze_training_performance()
