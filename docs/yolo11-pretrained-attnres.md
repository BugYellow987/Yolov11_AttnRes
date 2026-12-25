# 可沿用 YOLO11n-seg 預訓練的 Attention Residuals

新增模組 `C3k2AttnRes`，保留原版 C3k2 的 `cv1`、`cv2`、`m` 名稱與所有原有參數 shape。新增的參數只有 `attn_res.*.query`、`attn_res.*.gain`，不需要重新映射原版層號。

對應 YAML：`ultralytics/cfg/models/v11_2027/yolo11n-seg-attnres.yaml`。替換 backbone 第 2、4、6、8 層，保留原版 neck、三尺度 Segment 與全部 24 列的層索引，讓這一輪比較集中在 Attention Residuals。既有 `AttentionResiduals` 與其他模型設定不變。

## 聚合方式與初始化

保留 CSP 的 split/concat 與原始卷積變換。在 residual chain 中，儲存初始特徵 `v0` 及每層的原始 residual 更新量 `vi=Fi(hi)`；不把已累加的 hidden states 再當作獨立更新量。

```text
attention = sum(softmax_depth(query · RMSNorm(vi)) * vi)
original  = current + Fi(current)
output    = original + gain * (attention - original)
```

- `c3k=False`：沿外層 Bottleneck chain 聚合，保留每個 CSP 串接輸出。
- `c3k=True`：在每個 C3k 內的 Bottleneck chain 聚合，保留內外兩層 CSP 結構。
- `shortcut=False`：保持原本無 residual 的運算，不新增無作用的 routing 參數。
- `gain=0`：保持原版運算。gain 是可學習參數，沒有將其限制為固定值或凍結。
- query 零初始化代表均勻平均，不代表原版相加。第一步 query 梯度為零，但 gain 可以先學習；gain 離開零後 query 才開始學習深度選擇。
- 正規化、softmax 與加權聚合對 FP16/BF16 至少使用 FP32 統計，再轉回原 dtype。

此版本是 **CSP CNN 內的 gated local Attention Residuals 改編**，保留依內容對深度來源做 softmax 選擇的核心。它不等同論文的 Full AttnRes 或 Block AttnRes，也不宣稱原論文的準確率收益可以直接套用至 YOLO。[原論文](https://arxiv.org/abs/2603.15031)

## YAML 參數

參數順序沿用 C3k2，不沿用舊版 AttentionResiduals：

```yaml
# [c2, c3k, e]；repeats 仍由 parser 依尺度注入。
- [-1, 2, C3k2AttnRes, [256, False, 0.25]]
- [-1, 2, C3k2AttnRes, [512, True]]
```

不能直接把舊版 `[256, 0.25]` 留著只改模組名稱；新版會拒絕這種容易混淆的參數。`attn=True` 的另一種 PSA transform graph 不在本相容版支援範圍內；原版 YOLO11 使用的 `attn=False` 路徑有支援。

Parser 已將新模組加入 base/repeat modules，並套用原 C3k2 的 `legacy=False` 分類頭規則及 M/L/X 的 C3k 選擇規則。提供的 YAML 僅列 nano，對應 `yolo11n-seg.pt`。

## 載入與訓練

先確認 Spark 執行時載入的是已更新的本專案（必要時於專案根目錄執行 `pip install -e .`）。一般訓練方式：

```bash
yolo segment train \
  model=ultralytics/cfg/models/v11_2027/yolo11n-seg-attnres.yaml \
  pretrained=/path/to/yolo11n-seg.pt \
  data=/path/to/data.yaml \
  epochs=100 imgsz=640 batch=8 device=0 \
  overlap_mask=False mask_ratio=4 amp=False \
  resume=False seed=0 name=yolo11n-seg-attnres
```

以上訓練超參數是示例，效果比較應沿用原版實驗的設定。資料 nc 會覆蓋 YAML 的 80；若改成 8 類，分類分支部分 tensors 因 shape 不同而重新初始化是預期行為。backbone、neck、box、mask coefficient 與 prototype 的原有相容權重仍可沿用。新 query/gain 沒有 COCO 對應權重，正常保留初始化值。

## SPPF 的 activation

本專案目前 SPPF 的第一個投影預設 `act=False`；原版 YOLO11 使用 SiLU。這種差異沒有權重 tensor，單看載入數量不會發現。

因此 SPPF 新增可選的 `cv1_act`，預設仍為 False，既有 YAML 不改變行為。新 YAML 用 `[1024, 5, 3, False, True]` 開啟原版 YOLO11 的 activation。沒有全域改動其他模型的 SPPF。

## 檢查實際 checkpoint

以下工具要求權重已存在本機，不會自行下載：

```bash
python -m tools.check_yolo11_attnres_pretrained \
  --weights /path/to/yolo11n-seg.pt
```

它會以來源 class count 建模、逐項檢查所有原有 tensor 的 key/shape/複製值，並比較合成輸入的原始 box/class/mask-coefficient 預測及 prototype。它也會匹配來源 SPPF 是 SiLU 或 Identity，並將這個設定保留在候選模型 YAML。

如要保存已檢查的初始化：

```bash
python -m tools.check_yolo11_attnres_pretrained \
  --weights /path/to/yolo11n-seg.pt \
  --output yolo11n-seg-attnres-init.pt

yolo segment train \
  model=yolo11n-seg-attnres-init.pt \
  data=/path/to/data.yaml \
  epochs=100 imgsz=640 batch=8 device=0 \
  overlap_mask=False mask_ratio=4 amp=False \
  resume=False name=yolo11n-seg-attnres-checked
```

保存的是 FP32 初始化，不包含舊 optimizer／EMA／訓練進度。使用這份初始化時不用再指定另一份 `pretrained`。工具拒絕覆寫已存在的輸出檔。

## 測試

```bash
python -m pytest tests/test_c3k2_attnres.py --noconftest -o addopts= -q
```

測試不下載權重，涵蓋原有權重相容、train/eval 初始輸出、BN 統計、深度聚合、gain/query 梯度、FP16/BF16 統計、parser 分類頭、完整分割 loss/backward、EMA/deepcopy、序列化及 nc 覆蓋後的 trainer 重建。

已完成 CPU／PyTorch 2.6.0 驗證：

- 新版 24 項測試通過；既有 IIM、MSATMultiLabel 與 CSAR 相容版共 10 項回歸測試通過。
- 使用官方 assets v8.3.0 的實際 `yolo11n-seg.pt`：原有 561 個 tensors 全部複製且值一致，只新增 12 個 attention tensors。
- nc=80、nano：參數由 2,876,848 增至 2,877,094，只新增 246 個可學習參數。這個比例不代表相同的運算量或顯存增幅。
- 實際權重初始化的預測與 prototype 通過一致性檢查；FP32 checkpoint 儲存後重載，非正方形輸入的結果也通過一致性檢查。
- 已驗證從實際初始化權重重建 nc=8 模型時，box、mask coefficient、prototype 權重保留，gain 初始值仍為零。
- 未進行真實資料訓練、CUDA AMP、分散式訓練或部署匯出驗證。

此版本僅解決 Attention Residuals 的預訓練相容性；將它加入原本 10-CSAR/IIM/FSNetShuffle 架構時，仍須另行處理那些模組的通道與層號映射。相容性與合成測試通過不代表真實資料準確率已改善。
