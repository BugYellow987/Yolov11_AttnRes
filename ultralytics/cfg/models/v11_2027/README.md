# B1 貨櫃損傷實例分割架構

以 [test02.yaml](test02.yaml) 為共同基準。每份 YAML 只替換表中指定層的模組，保留其餘層、來源、重複次數、通道設定與參數。五版可各自與 B1 比較，彼此沒有相依關係。

| 設定 | 替換層 | 新模組 | n 版總參數（7 類） | 相對 B1 增量 |
| --- | --- | --- | ---: | ---: |
| [test02](test02.yaml) | 基準 | B1 | 3,556,065 | 0 |
| [test03](test03.yaml) | 18 | Segment26Guided | 3,558,001 | 1,936 |
| [test04](test04.yaml) | 15、16 | FlowCSAR | 3,567,063 | 10,998 |
| [test05](test05.yaml) | 12、13 | StripFSNetShuffle | 3,566,977 | 10,912 |
| [test06](test06.yaml) | 11、12 | WaveletFSNetShuffle | 3,563,073 | 7,008 |
| [test07](test07.yaml) | 6、8 | GatherAttentionResiduals | 3,604,529 | 48,464 |

所有設定沿用 B1 的 `nc: 80` 與五組 scales。上表以 `nc=7`、`scale=n` 解析後計算全部參數，含凍結參數。檔名未指定尺度時，本專案預設採用第一組 `n`。參數量無法直接反映顯存用量或速度。

## 五個研究假設

### test03　保留細小缺口的遮罩邊界

原有 Proto26 先把 P2 縮到 P3 再融合。參考 [SAPA（NeurIPS 2022）](https://proceedings.neurips.cc/paper_files/paper/2022/hash/83ccb398f3ce9c4d137011f36a03c7d4-Abstract.html)，另用第 2 層原生 P2 的每個位置查詢第 15 層 P3 的 3×3 鄰域，依相似度重組特徵。將結果投影成 32 個通道，逐通道加回原有遮罩原型。框、分類、遮罩係數及輔助輸出沿用 B1。

優先觀察割破（C）與破洞（H）的輪廓是否更完整。局部加權也可能讓窄縫變平滑。這條路徑要求 P2 的高、寬都為 P3 的兩倍。

### test04　讓不同尺度的特徵在融合前對齊

參考 [SFNet 的 Flow Alignment Module（ECCV 2020）](https://arxiv.org/abs/2002.10120)，對 P4→P3、P5→P3、P5→P4 各自預測二維位移，以雙線性取樣後送進原有 CSAR。每軸位移限制在來源特徵圖的一格內。P5 輸出及細尺度往粗尺度的路徑維持原樣。

觀察同一損傷在不同尺度下是否減少邊界偏移。初始位移為零時即採雙線性取樣，與 B1 的最近鄰插值不同，因此這組比較涵蓋插值和可學習位移兩項效果。

### test05　利用貨櫃板紋的方向性

參考 [Strip Pooling（CVPR 2020）](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hou_Strip_Pooling_Rethinking_Spatial_Pooling_for_Scene_Parsing_CVPR_2020_paper.pdf)，在 P3、P4 的 FSNetShuffle 輸出分別沿整列、整欄取平均，經方向卷積產生逐位置、逐通道的倍率。初始倍率為 1。

觀察規則板紋、接縫與長條割痕的混淆。斜拍使板紋偏離水平或垂直時，效果可能減弱。

### test06　分開處理細節與低頻輪廓

參考 [WTConv（ECCV 2024）](https://arxiv.org/abs/2407.05848)，在 P2、P3 的 FSNetShuffle 後做兩層 Haar 分解。每層對四個子頻帶做獨立的 3×3 深度卷積，第二層只分解第一層的低頻分量。逐層逆轉換後加回空間特徵。

觀察生鏽（R）的細碎紋理與折斷（B）的邊緣是否更完整，也要留意漆面紋理與壓縮雜訊造成的誤判。

### test07　用全圖資訊區分局部凹陷與大範圍變形

參考 [A²-Nets（NeurIPS 2018）](https://proceedings.neurips.cc/paper/2018/hash/e165421110ba03099a1c0393373c5b43-Abstract.html)，在第 6、8 層的 AttnRes 各自聚合八個全圖特徵向量，再讓每個位置選擇其組合。這八個向量由影像內容決定，與類別數無關。

觀察局部凹陷（D）與大範圍變形（X）是否較少混淆，以及同張影像有多處損傷時，遮罩會不會錯誤連成一片。

## test08　完整保留 YOLO11-seg 預訓練權重

[test08](test08.yaml) 不以 B1 為基準，而是以官方 [yolo11-seg](../11/yolo11-seg.yaml) 為底，層號與來源順序都不變。三種模組改成旁路，不取代原版層：

`輸出 = 原版輸出 + gamma × 旁路`，`gamma` 逐通道學習，初始為 0。

| 層 | 模組 | 旁路 |
| --- | --- | --- |
| 6、8 | C3k2AttnRes | AttentionResiduals |
| 12、15、18、21 | ConcatFSNetShuffle | FSNetShuffle |
| 16、19、22 | C3k2CSAR | CSAR（P3、P4、P5 來源） |
| 9 | SPPF11 | 無；補回 YOLO11 在 `cv1` 使用的 SiLU |
| 23 | SegmentTransfer | 無；分類分支維持 COCO 的寬度，只有最後一層隨類別數改變 |

8 類、依 `state_dict` 計算的載入比例（含 BatchNorm 緩衝）：

| 尺度 | 模型中來自預訓練 | 預訓練權重被使用 |
| --- | ---: | ---: |
| n | 82.5% | 99.33% |
| s | 80.9% | 99.69% |
| m | 82.5% | 99.73% |
| l | 84.6% | 99.78% |
| x | 84.6% | 99.85% |

n 以 `yolo11n-seg.pt` 實測；其餘尺度以同形狀的官方架構計算。80 類時，載入後的輸出與 `yolo11n-seg.pt` 完全相同。

本專案的 `SPPF` 採 YOLO26 寫法，`cv1` 沒有 SiLU。直接用 `yolo11-seg.yaml` 或 `yolo11n-seg.pt` 重新訓練時，權重雖會載入，輸出卻與官方權重不同。與 test08 比較的原版基準也應使用 `SPPF11`。

模組實作：[pretrained_bypass.py](../../../nn/modules/pretrained_bypass.py)。測試：[test_pretrained_bypass.py](../../../../tests/test_pretrained_bypass.py)。已在 CPU 完成短訓練、重新載入、推論與 TorchScript 匯出；尚未驗證 GPU、AMP 與正式訓練的準確率。

## 整合與檢查範圍

五版皆保留第 18 層的來源 `[15, 2, 16, 17]`，依序為 P3、P2、P4、P5。新機制依論文概念改寫為 PyTorch 模組，細節與原論文各有差異。若移到另一台主機，需一併同步 [模組實作](../../../nn/modules/b1_variants.py)、[模組匯出](../../../nn/modules/__init__.py) 與 [模型解析器](../../../nn/tasks.py)。

已檢查 YAML 差異、模型解析、B1 既有權重鍵與形狀，以及新模組的無資料張量尺寸。檢查涵蓋 7 類的 n、s、m、l、x 和 80 類的 n。未載入 checkpoint，未跑訓練、驗證或推論。各版效果均待實測。
