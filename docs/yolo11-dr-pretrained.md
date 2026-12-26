# 延續 YOLO11n-seg 權重的 IIM／10-CSAR／MSAT 多標籤分割

新模型：`ultralytics/cfg/models/v11_2027/yolo11n-10csar-dr-msat-pretrained.yaml`。

保留 `yolo11-10csar-dr-msat-0911.yaml` 的 IIM、Attention Residuals、FSNetShuffle、兩輪共 10 個 CSAR、5 個 MSATMultiLabel、五尺度偵測及重疊多標籤監督，並建立可驗證的 YOLO11n-seg 權重傳遞路徑。舊 YAML 與舊模組不被覆蓋。

主要取捨：保留原版 FPN／PAN 及其所有預訓練參數，再接五尺度融合，因此不再是「完全以 CSAR 取代 FPN／PAN」的同一張計算圖。新增分支仍有大量新參數需要訓練；載入全部來源權重不表示新模型全部已有預訓練。

## 架構

```mermaid
flowchart TD
    A[RGB] --> B[原版全寬 RGB stem + gated YOLA IIM]
    B --> C[原版 C3k2 變換 + gated AttnRes / Shuffle]
    C --> D[原版 SPPF / C2PSA / FPN-PAN]
    C --> E[P2]
    D --> F[P3 / P4 / P5]
    F --> G[新增 P6]
    E --> H[五尺度 CSAR ×5]
    F --> H
    G --> H
    H --> I[五尺度 Shuffle ×5]
    I --> J[五尺度 CSAR ×5]
    J --> K[MSATMultiLabel ×5]
    K --> L[五尺度 Segment26MultiLabel + gated prototype fusion]
```

全域 YAML 層索引：

| 索引 | 模組 | 預訓練處理 |
|---|---|---|
| 0 | IIMStemPretrained | 完整 RGB Conv 的 key/shape 不變，IIM residual gain=0 |
| 2、4、6、8 | C3k2AttnResShuffle | 原 cv1/cv2/m 不變，內部 AttnRes 與輸入/輸出 Shuffle 從零 gain 開始 |
| 其餘 0～22 | 原版 Conv／SPPF／C2PSA／FPN-PAN | 舊層號與通道保留 |
| 23 | P6 Conv | 新分支 |
| 24～28 | CSARPretrained ×5 | 最後投影 BN weight/bias=0，保留參考尺度 |
| 29～33 | FSNetShufflePretrained ×5 | shuffle gain=0；輸出通道等於參考尺度 |
| 34～38 | CSARPretrained ×5 | 同第一輪 |
| 39～53 | MSATMultiLabelPretrained ×5＋Index | output_scale=0；輔助 logits 照常監督、學習 |
| 54 | Segment26MultiLabelPretrained | 原三尺度 head 分支按 stride 映射，新增 P2/P6 分支 |

nano 五尺度寬度為 `[64, 64, 128, 256, 256]`，輸入 640 時尺寸為 `[160, 80, 40, 20, 10]`。P2 不再以早期通道壓縮阻斷原 backbone Conv 的權重傳遞。分割頭輸入順序仍為 P3、P2、P4、P5、P6，stride 為 `[8, 4, 16, 32, 64]`，prototype 為 stride 4。

## 每個模組保留的核心

- IIM：保留對數 RGB 色差、共享零均值卷積核。完整 RGB stem 與 IIM residual 相加，取代原先各占半寬的串接融合。
- Attention Residuals：沿用已驗證的 C3k2AttnRes，在 residual chain 對初始特徵及原始更新量做 RMS normalization／深度 softmax，保留 CSP。
- Shuffle：保留投影、尺寸對齊、channel shuffle 與卷積精煉；gain 從參考分支逐步過渡到原 Shuffle 輸出。
- CSAR：Q/K/V 跨尺度選擇及 residual 公式不變，只調整最後投影的初始值。
- MSAT：保留 state attention、8×8 window attention、class query 與輔助 logits；只把主特徵 residual 的初始 output_scale 設為零。輔助 loss 可在第一步訓練 state/class 分支。
- Prototype：保留原版 Proto 解碼器的 cv1、upsample、cv2、cv3。新增多尺度融合用 `P3 + gain * (fusion - P3)` 過渡，gain=0 時保留原 prototype；heatmap/seedmap 輔助分支仍保留。
- Loss：沿用 v8MultiLabelSegmentationLoss、gain=0.5、cooccurrence_weight=2.0，必須 `overlap_mask=False`。監督涵蓋所有類別，未硬編碼 D/R ID。

上述是可微調的相容變體，不能宣稱計算圖與原 0911 相同，也不能將之稱為論文 Full／Block AttnRes 的完整重現。

## 權重映射

原版 0～22 層所有原參數保留原 key；原分割頭第 23 層移到第 54 層：

| 原分支 | 新分支 |
|---|---|
| P3：0 | P3：0 |
| P4：1 | P4：2 |
| P5：2 | P5：3 |

box `cv2`、classification `cv3`、mask coefficient `cv4` 都依此映射；`proto` 解碼器與 DFL 也複製。P2（分支 1）與 P6（分支 4）新增，不能宣稱其預測已預訓練。

在所有新增 main-path gain 為零時，原 P3/P4/P5 的 raw predictions 與 prototype 應可重現來源。五尺度輸出額外包含 P2/P6 anchors，所以**整個新模型輸出並不與原三尺度輸出完全相同**。

## 在 Spark 使用

先同步完整 Python 修改、YAML 與工具，不能只複製 YAML。必要檔案：

```text
ultralytics/nn/modules/block.py                 # C3k2AttnRes / SPPF 相容選項
ultralytics/nn/modules/pretrained_dr.py          # 本輪新增相容模組
ultralytics/nn/modules/__init__.py               # 匯出
ultralytics/nn/tasks.py                          # 匯入與 parser 註冊
ultralytics/cfg/models/v11_2027/yolo11n-10csar-dr-msat-pretrained.yaml
tools/prepare_yolo11_dr_pretrained.py
```

於專案根目錄、已安裝此專案的 venv 執行：

```bash
python -m tools.prepare_yolo11_dr_pretrained \
  --weights /path/to/yolo11n-seg.pt \
  --output yolo11n-dr-pretrained-init.pt
```

工具要求本機已存在的、未 fuse 的 nano checkpoint，不自行下載。會逐項驗證來源 key/shape/複製值，匹配來源 SPPF activation，在合成輸入驗證原三尺度及 prototype，然後另存 FP32 初始化與 `yolo11n-dr-pretrained-init.transfer.json` 逐 tensor 映射表。已有輸出檔時停止，避免覆寫。

訓練改用準備好的 `.pt`：

```bash
yolo segment train \
  model=yolo11n-dr-pretrained-init.pt \
  data=/path/to/data.yaml \
  epochs=100 imgsz=640 batch=8 device=0 \
  optimizer=AdamW amp=False \
  overlap_mask=False mask_ratio=4 resume=False \
  name=yolo11n-dr-pretrained
```

epochs、batch、lr0、weight_decay、seed 及其他設定應與原 AdamW 實驗一致，上述為示例。**不要再加 `pretrained=yolo11n-seg.pt`，也不要只用新 YAML 配原權重訓練**，否則會失去第 23→54 層與尺度分支映射。

初始化不含 optimizer／舊 epoch／EMA，使用 `resume=False`。之後是否能 `resume=True`，依正常訓練 checkpoint 是否仍保留 optimizer/epoch 狀態判斷。

資料 nc 會覆蓋模型 nc。80→8 類時，分類及 MSAT/heatmap/seedmap 等類別相關 tensors 會部分重建；backbone、PAN、box、mask coefficient 與原 prototype 解碼器仍可沿用。準備階段的「561/561 來源 tensors」與 trainer 從完整新模型重建 nc=8 時顯示的 `Transferred .../...` 是不同統計。

## 驗證結果

CPU／PyTorch 2.6.0：

- 官方 assets v8.3.0 `yolo11n-seg.pt` 的 **561/561** 個來源 tensors 全部映射、複製值一致。
- 來源參數 2,876,848；新模型 nc=80 為 13,131,426，nc=8 為 12,955,946。新模型約有 1,025 萬新增參數，並不是全部都已有 COCO 預訓練。
- 初始 P3/P4/P5 預測及 prototype 通過一致性檢查；新增 P2/P6 預測另計。
- FP32 初始化儲存重載、80→8 類重建、重疊 D/R 多標籤目標、兩步梯度更新、EMA/deepcopy、啟用新分支後 Conv-BN fuse 已驗證。
- 17 項新增測試與 34 項既有回歸測試通過。
- 已用兩張合成訓練影像、一張合成驗證影像，完成標準 `YOLO.train` 一個 epoch，驗證 nc 覆蓋、AdamW、七項 loss、checkpoint 儲存及最終驗證入口。這是程式 smoke test，不是精度評估。
- 尚未驗證 Spark CUDA AMP、多 GPU、長時間訓練、部署匯出或真實資料效果。

重跑：

```bash
python -m pytest tests/test_yolo11_dr_pretrained.py --noconftest -o addopts= -q
```

這版的計算與顯存成本會高於原版 YOLO11n-seg。保留完整預訓練主路徑能提供較好的初始化條件，但新增融合模組是否改善 D-with-R／D-without-R 的 recall/AP，仍須以固定切分及訓練預算比較。
