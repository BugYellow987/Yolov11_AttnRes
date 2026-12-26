# 祥瑞圖：輕量六 CSAR 的 YOLO11n-seg 權重相容版

模型：`ultralytics/cfg/models/v11_2027/yolo11n-6csar-pretrained.yaml`。

以提供的 22 列架構為基礎，保留四個 Attention Residuals＋FSNetShuffle backbone 階段、兩輪共六個 CSAR、最後 `[18, 2, 19, 20]` 的 Segment26。這個輸入實際是 **P3／P2／P4／P5 四尺度**，不是註解所寫的三尺度。

不加入上一版額外的 FPN/PAN、MSAT、IIM 或 P6。

## 相容性與取捨

這張圖完全移除了原 YOLO11 FPN/PAN。若要把那些卷積權重也完整放入運算圖，必須重新保留相應 neck 計算，會偏離這次精簡目標。因此這版的目標是：

1. 完整移植原 backbone 的全部參數。
2. 完整移植原分割頭對應的 P3/P4/P5 box、classification、mask coefficient、DFL 與 prototype 解碼權重。
3. 原 FPN/PAN 六個帶參數模組的權重明確列為未使用，不放進不相關的 Q/K/V，也不保存成未參與 forward 的占位參數來宣稱 100% 沿用。

官方 `yolo11n-seg.pt` 實測：沿用 **423/561 tensors**、**2,083,152/2,876,848 個原參數（約 72.4%）**。未使用的 138 tensors／793,696 參數都來自被移除的 FPN/PAN。

## 對提供 YAML 的必要調整

| 位置 | 修改 | 原因 |
|---|---|---|
| 2、5、8、11 | AttentionResiduals → C3k2AttnRes | 保留原 C3k2 的 cv1/cv2/m 結構及原參數 shape |
| 第 3 層 FS | 輸出 nominal 128→256 | nano 輸出 64，保留下一個原版 Conv 的輸入寬度 |
| 第 6 層 FS | 輸出 nominal 256→512 | nano 輸出 128，同上 |
| 四個 FS | FSNetShufflePretrained，target=1 | 從原 transformed block 的輸出開始學習，不以取模後的錯誤 target 作基準 |
| 第 13 層 SPPF | 原版 SiLU activation | 保留來源運算；工具會依實際來源 Identity/SiLU 調整 |
| 第 15、18 層 P3 CSAR | nominal 512→256 | nano 輸出 64，與原版分割頭及 prototype 介面相同 |
| 六個 CSAR | CSARLitePretrained | 最後投影 BN 從零開始，讓新 attention 逐步加入 |
| 第 21 層 | Segment26LitePretrained | 原 decoder 沿用，多尺度 prototype 融合由零 gain 開始 |

保留 C3k2 的權重結構不等於取消 Attention Residuals：本版本仍使用 RMS normalization、learned query、深度 softmax 與可學習 gain，保留在 CSP residual chain 內。

第一輪 P3 的 backbone 參考特徵是 128 nano channels，但原 Segment 的 P3 分支需要 64。這個必要投影以成組平均初始化，每個來源 channel 都參與，而非隨機投影或直接丟棄一半特徵。它沒有原 PAN 特徵融合的預訓練，仍需訓練。

## 權重映射

原版 backbone 層 → 新層：

```text
0→0, 1→1, 2→2, 3→4, 4→5, 5→7,
6→8, 7→10, 8→11, 9→13, 10→14
```

原版分割頭 `model.23` → `model.21`，分支依尺度映射：

```text
P3：0→0
P4：1→2
P5：2→3
P2：新增分支 1
```

移除的原 neck 模組為原第 13、16、17、19、20、22 層；其所有未用 tensors 會寫進 transfer JSON。

原 backbone 初始特徵可重現。分割頭與 decoder 也會在「相同的新 neck 特徵」上驗證與來源一致；**整體預測不會等同原 YOLO11n-seg**，因為 FPN/PAN 已移除，且多出 P2 分支。

## 在 Spark 使用

需同步完整 Python 註冊、模組與 YAML，不能只傳 YAML：

```text
ultralytics/nn/modules/block.py                 # C3k2AttnRes 與 SPPF 選項
ultralytics/nn/modules/pretrained_dr.py          # FSNetShufflePretrained 共用模組
ultralytics/nn/modules/pretrained_6csar.py        # 本次新增的 CSAR／Segment26 相容版
ultralytics/nn/modules/__init__.py
ultralytics/nn/tasks.py
ultralytics/cfg/models/v11_2027/yolo11n-6csar-pretrained.yaml
tools/prepare_yolo11_6csar_pretrained.py
```

在已安裝此專案的 venv、專案根目錄執行：

```bash
python -m tools.prepare_yolo11_6csar_pretrained \
  --weights /path/to/yolo11n-seg.pt \
  --output yolo11n-6csar-init.pt
```

工具要求已存在的、未 fuse 的 nano checkpoint。會檢查保留參數的 key/shape/複製值、backbone 特徵、同特徵上的分割頭與 decoder 行為，再另存 FP32 初始化與 `.transfer.json`。已有輸出時停止。

訓練時改用產生的 `.pt`，其餘超參數沿用原本 AdamW 實驗：

```bash
yolo segment train \
  model=yolo11n-6csar-init.pt \
  data=/path/to/data.yaml \
  epochs=100 imgsz=640 batch=8 device=0 \
  optimizer=AdamW amp=False \
  overlap_mask=False mask_ratio=4 resume=False \
  name=yolo11n-6csar-pretrained
```

上述 epochs/batch 是示例；lr0、weight_decay、seed 等請保持與對照實驗相同。不要再加 `pretrained=yolo11n-seg.pt`，也不要直接用新 YAML 配原權重開始正式訓練，否則會失去層號／分支映射。

80→8 類時，分類與 semantic/heatmap/seedmap 等類別相關 tensors 部分重建是預期行為；原 backbone、box、mask coefficient 與原 prototype decoder 仍可沿用。

此版本沿用正常 Segment26 的 semantic、heatmap、seedmap 輔助目標，不包含上一版 MSAT 的多標籤輔助 loss。`overlap_mask=False` 保留獨立 instance masks。

## 驗證

```bash
python -m pytest tests/test_yolo11_6csar_pretrained.py --noconftest -o addopts= -q
```

已通過 11 項新測試，包含圖結構、所有保留權重、未用 PAN 報表、非正方形輸入、P3 確定性降維、四尺度輸出、prototype stride 4、Segment26 全部輔助 loss、兩步訓練與梯度、EMA、80→8 類重建、儲存重載及啟用新分支後的 Conv-BN fuse。

另外 52 項既有相容版、IIM、MSAT、六 CSAR 與原分割模型回歸測試通過。原六 CSAR 測試仍期待舊三尺度，已依既有 YAML 的 `[18, 2, 19, 20]` 校正為四尺度；沒有因此更改原模型 YAML。已用原官方權重產生的初始化，完成標準 `YOLO.train` 一個 epoch 的合成資料訓練、80→8 類重建、AdamW、checkpoint 儲存及最終驗證入口。

## 與上一版的本機比較

CPU／PyTorch 2.6.0、單執行緒、FP32、batch=1；排除模型建構／資料讀取／optimizer.step，warmup 一次後取三次中位數。兩版都用 nc=8；訓練測試包含各自的 loss 與 backward，兩者的輔助目標依架構不同。

| 項目 | 上一版 10-CSAR＋MSAT | 本版 6-CSAR |
|---|---:|---:|
| nc=8 參數 | 12,955,946 | 4,427,683 |
| 128×128 合成 loss＋backward | 321.3 ms | 81.9 ms |
| 640×640 forward，不含 NMS | 2,234.3 ms | 316.1 ms |

參數減少約 65.8%；此 CPU 合成測試中 loss/backward 約快 3.9 倍、forward 約快 7.1 倍。這不是 Spark GPU 的實測，不能用來保證同樣倍數。未進行真實資料訓練效果、CUDA AMP、多 GPU或部署匯出驗證。

精簡架構及沿用權重並不能保證真實 D/R recall/AP 改善，需在同一資料切分與訓練預算驗證；本機 CPU 耗時也不能直接當作 Spark GPU 的速度倍數。
