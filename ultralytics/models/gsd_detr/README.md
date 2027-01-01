# GSD-DETR（ResNet-50）

依 Zhao 等人的 [GSD-DETR 論文](https://doi.org/10.1109/TIM.2026.3709351) 圖 1–5、式 (1)–(19) 重建。這是獨立實作，輸出類別與邊界框，不含實例遮罩或作者權重。

## 建立模型

在本專案根目錄使用目前的 Ultralytics 原始碼。模型建構不下載檔案。

```python
from ultralytics.models.gsd_detr import GSDDETR

detector = GSDDETR()  # 預設讀取 gsd-detr-r50.yaml
budget = GSDDETR("ultralytics/cfg/models/rt-detr/gsd-detr-r50-budget.yaml")  # 降低計算量的對照版本
```

[模型設定](../../cfg/models/rt-detr/gsd-detr-r50.yaml) 的 `nc: 6` 對應論文的貨櫃資料。以此入口交由 Ultralytics 建立訓練模型時，類別數由資料集的 `nc` 覆蓋。若要改組態，可傳入自己的 YAML 路徑。這份 YAML 由 `GSDDETR` 解析，請使用上面的匯入方式。可傳入本實作儲存的完整 Ultralytics checkpoint 路徑。

[介面](adapter.py) 沿用 RT-DETR 的方形影像讀取、驗證與結果格式。網路和損失分別由 [model.py](model.py) 和 [loss.py](loss.py) 定義。原本的 YOLO11 設定不會啟用這些模組。

## 訓練

在 Windows 使用多程序載入時，將訓練入口放在主程式保護區內。

```python
from ultralytics.models.gsd_detr import GSDDETR

if __name__ == "__main__":
    GSDDETR().train(data="container.yaml", device=0)
```

將 `container.yaml` 改成自己的偵測資料集路徑。GSDTrainer 依第 III-A 節與表 II 預設訓練 120 輪、batch 32、640 × 640、AdamW、weight decay 0.0001。ResNet 的基準學習率是 `lr0` 的一半，預設分別為 0.0001 與 0.0002。暖身與後續衰減沿用本專案的排程，偏置暖身起始值設為 0。可在 `train()` 指定參數覆蓋預設值。

訓練時先將 Mosaic 畫布裁切到指定尺寸，再執行 MixUp。論文未列出增強機率，本版使用 `mosaic=1.0`、`mixup=0.1`，沿用框架最後 10 輪關閉混合增強的設定。

單卡顯存有限時可用 `batch=8, nbs=32`。GSDTrainer 在 CPU 組成一次更新所需的 32 張影像，每次送 8 張到裝置做前向與反向傳播，最後才做一次梯度裁切及更新。分類分母是整批配對數加上 0.1 倍未配對查詢數，框損失按整批配對數平均，蒸餾按影像數平均。配對數逐圖取標註數和 query 數的較小值。一般模式下，最後不足 32 張也會更新。若想每 8 張就更新一次，請同時設定 `batch=8, nbs=8`。分批後 BatchNorm 統計與 Dropout 隨機結果仍可能不同。

## 貨櫃資料驗證

```python
from ultralytics.models.gsd_detr import GSDDETR

metrics = GSDDETR("runs/detect/train/weights/best.pt").val(data="container.yaml", imgsz=640)
print({k: v for k, v in metrics.results_dict.items() if k.startswith("gsd/")})
```

[驗證器](val.py) 另列 `gsd/AP`、`AP50`、`AP75`、`AP_small`、`AP_medium`、`AP_large` 及每類 `AP_<id>_<name>`，同時寫入訓練的 `results.csv`。例如類別表中的 scratch 會依實際 ID 顯示。指標介於 0 和 1，無對應標註顯示 -1 並排除於平均值之外。原有 Ultralytics fitness 和選取 best.pt 的準則維持不變。

這組額外指標針對一般 YOLO 框標註。依原圖寬高還原座標，採 COCO 風格的框面積分組，分界為 32²、96² 像素，兩端都含邊界。各圖各類依分數取前 100 筆，在 IoU 0.50 至 0.95 每隔 0.05 進行一對一配對，使用 101 個召回率取樣點。區間外的標註及與其匹配的預測不計分。這些面積分組與論文第 III-A 節的「細粒度」描述不同，原文未明定貨櫃 AP 的面積門檻。YOLO 標註沒有 crowd 或原始遮罩面積，正式 COCO 評測仍應使用官方標註。

## PyTorch 介面

如需自行管理 PyTorch 流程，可直接建立模組。

```python
from ultralytics.models.gsd_detr import Config, GSDDETRNet, criterion

network = GSDDETRNet(Config(classes=8), checkpoint_encoder=True)
```

- 輸入為 RGB 浮點張量 `[B, 3, H, W]`，範圍為 0 到 1，模型內部做 ImageNet 正規化。預設隨機初始化。可用 `backbone_weights` 指定本機 torchvision ResNet-50 的完整 state dict。
- 訓練模式回傳各 decoder 層的 `(logits, boxes)` 清單與顯著性蒸餾損失。呼叫 `criterion(output, targets)` 時，每張圖提供同裝置的 `[N, 5]` 浮點張量，每列為從 0 起算的類別 ID 與正規化的 `cx, cy, w, h`。空圖使用 `[0, 5]`。回傳總損失和未加權的 DMP 分類、L1、GIoU、蒸餾四項數值。
- 評估模式只回傳最後一層的 `[B, Q, C+1]` logits 與 `[B, Q, 4]` 正規化中心點寬高框。最後一類為背景。Ultralytics 介面會套用 softmax、選出最高前景分數並排序，不做 NMS。
- 640 × 640 輸入產生 8,400 個 token。編碼器使用全域多頭自注意力，開啟 `checkpoint_encoder` 可用重算換取較低的訓練顯存用量。需要支援 SDPA 的 PyTorch 2.x、相容的 torchvision 與 SciPy。

## 論文規格與實作假設

| 部分 | 論文依據 | 本版對未明定細節的處理 |
| --- | --- | --- |
| Backbone 與 Transformer | 式 (1)–(2)，ResNet-50 步幅 8、16、32 | 各尺度先以 1×1 卷積對齊通道，展平串接後做共享線性投影，再加二維正弦位置編碼和可學習尺度向量。編碼器與解碼器各 6 層、256 維、8 頭、100 個 queries。FFN 設為 2432 是為了接近表 III 的參數量，原文未指定寬度 |
| MG-SAE | 圖 2、式 (4)–(8)，Token Energy 取自 FFN 經第二次 Add & Norm 後的 T_ffn | LayerNorm 後所有通道的均方值接近固定，因此取正向活化的平方平均。將此能量及灰階梯度最大池化值各自逐圖 min-max 正規化，串接後經 2→16→1 MLP 與 sigmoid |
| 顯著性蒸餾 | 圖 2，僅訓練期間使用 decoder cross-attention | 最後一層對 heads 和 queries 取平均、停止梯度、逐圖正規化，以 MSE 監督各層 gate，權重 0.1 |
| FGA-Dual | 式 (9)–(16)，2D FFT 高通及 Sobel 幅值與方向，分別增強 K、V | 各尺度獨立處理，高通半徑 0.125 cycles/pixel。兩分支各有 K/V 投影，可學習融合係數初值均為 0.1。極小梯度的方向設為零 |
| 配對與 DMP | 式 (17)–(19)、表 II、IX。分類、L1、GIoU 權重為 1、5、2，αd 與 βd 均為 1 | 各層獨立做一對一 Hungarian 配對，成本為負類別機率、L1、負 GIoU 的加權和。γ₀ 預設 0.5，熵只計前景類別。配對權重停止梯度，僅乘正樣本分類交叉熵，未配對背景權重 0.1。各層損失取平均 |

圖 1 另標示 MAL 與 Dense One-to-One。第 II-D 節以動態指數取代固定指數，式 (19) 只對分類損失加權一次。預設採用多層一對一監督與動態加權。正文未提供額外 MAL 的獨立損失及係數，因此未重複加權。

圖 3 的幾何 MLP 為 d → 2d → d。預設 `geometry_layout: figure3` 將幅值與方向分別以可學習線性層投影至 d/2，依式 (14) 串接為 d 維。如何對齊通道是重建假設。要重建舊版結構，將 `geometry_layout` 設為 `concat`、`ffn` 設為 2048、`token_stride` 設為 1。舊版完整 checkpoint 仍可用原入口載入。

## 消融設定與復現限制

複製模型 YAML，依下表調整 `architecture` 下的三個開關與 `loss.weighting`，再以 `GSDDETR("自訂設定.yaml")` 載入。關閉 MG-SAE 時會同步停用蒸餾。停用的頻域或幾何分支不建立對應參數，也不計算該分支。

| 同一模型內的對照 | mg_sae | frequency | geometry | weighting |
| --- | --- | --- | --- | --- |
| 關閉三項增強 | false | false | false | none |
| 僅 MG-SAE | true | false | false | none |
| MG-SAE 加頻域 | true | true | false | none |
| MG-SAE 加幾何 | true | false | true | none |
| MG-SAE 加完整 FGA-Dual | true | true | true | none |
| 固定指數對照 | true | true | true | mal |
| 完整模型 | true | true | true | dmp |

`none` 讓配對正樣本的分類權重為 1，`mal` 使用 IoU 的 γ₀ 次方，`dmp` 使用式 (17)–(19)。這些設定供本實作內部比較，關閉增強後仍保留多尺度特徵，無法直接代表表 VIII 的其他偵測器。

在專案根目錄執行以下命令，可產生一組對照設定或檢查兩個版本的推論計算量。第一行會建立新目錄，已有同名目錄時會停止以保護現有檔案。

```powershell
python -m ultralytics.models.gsd_detr.experiments --ablations runs/gsd-ablations
python -m ultralytics.models.gsd_detr.experiments --imgsz 640
python -m ultralytics.models.gsd_detr.experiments --imgsz 640 --model ultralytics/cfg/models/rt-detr/gsd-detr-r50-budget.yaml
```

產生的 13 份 YAML 包含上表 7 組設定，加上表 IX 其餘 6 組 αd、βd。表 VII 與表 X 的分支比較應使用相同資料切分、種子、預訓練來源與排程。指令只建立設定，沒有執行 120 輪訓練。

| 六類、640 × 640 | Token 數 | 參數量 | 估算 GFLOPs |
| --- | ---: | ---: | ---: |
| 論文表 III、IV | 未列 | 45.1M | 98.6 |
| 預設，保留式 (1)–(2) 的所有位置 | 8,400 | 45,103,571 | 688.86 |
| [低計算量對照](../../cfg/models/rt-detr/gsd-detr-r50-budget.yaml) | 974 | 45,103,571 | 98.85 |

對照版使用 `token_stride: 3`，在串接前將三尺度投影特徵分別平均池化至 27×27、14×14、7×7，原圖 Sobel 提示做對應的最大池化。這會改動式 (2) 的輸入並可能影響小缺陷召回率，原文沒有說明採用此操作。兩版皆保留全域注意力。[估算工具](experiments.py) 依一次實際前向的形狀統計卷積、Sobel、線性投影及注意力 QK 和 AV，乘加各計一次。FFT、正規化、啟用函數、池化與其他逐元素運算未計入。作者未揭露統計口徑，計算量接近無法證明架構、FPS 或準確率相同。

在專案根目錄執行 `python -m unittest discover -s tests -p test_gsd_detr.py -v` 可檢查公式、資料增強、學習率分組、各分支梯度及推論輸出。
