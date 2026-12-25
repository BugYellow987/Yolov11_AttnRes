# test02：保留 YOLO11n-seg 預訓練的 CSAR 對照版

這版用來驗證「在已預訓練的 YOLO11n-seg 後加入 CSAR」是否有收益，不宣稱預訓練不足是訓練失敗的唯一原因，也尚未證明準確率提高。

## 與提供的 test01 比較

- test01 的 0～5 層與本專案原版相同；第 6、8 層替換 C3k2 後，對應模組無法完整沿用預訓練。第 7、9、10 層仍可能沿用相容權重。
- test01 以 CSAR 取代原版 neck，並將分割頭由第 23 層移到第 14 層。預設載入依 key 與 shape 配對，不會自動重新映射分割頭。
- Segment26 不要求第二個輸入必須為 P2；輸入 P2 會增加偵測分支。選擇 Segment26 也同時引入不同的 prototype 與額外訓練目標。
- 本專案 CSAR 先把每個來源調整到 target 尺寸，再計算 attention。因此 P2 作為來源、P3 作為 target，不代表計算 P2 全解析度的空間 attention；其 attention 軸是來源尺度。

test02 保留原版 backbone 與完整 FPN/PAN neck（0～22），三個 CSAR 都讀取原版 neck 的 P3/P4/P5（16/19/22），分別輸出相同通道與解析度。最後使用標準 Segment（第 26 層），維持 stride `[8, 16, 32]` 與 stride-4 prototype。

先不替換 AttentionResiduals、不新增 P2 偵測，也不更換 Segment26，以便釐清 CSAR 本身的影響。這個版本保留完整 neck 並額外增加 CSAR，不能宣稱會比 test01 更省算力。

## 準備與訓練

在已安裝此專案的訓練環境、專案根目錄執行：

```bash
python -m tools.prepare_yolo11_pretrained_csar \
  --weights /path/to/yolo11n-seg.pt \
  --output yolo11n-pretrained-csar-init.pt
```

準備工具會檢查模組、連線與每個權重 shape。將原版分割頭 `model.23.*` 映射成 `model.26.*`，要求來源 tensors 全部相容；三個 CSAR 最後投影的 BN weight/bias 設成 0，使初始輸出等同其目標輸入。這不是把整個模組凍結，最後 BN 的 affine 參數仍能學習，內部分支會在 residual 啟動後逐步收到梯度。

工具會另存初始化 checkpoint，不帶 optimizer、EMA 或舊訓練進度。輸出已存在時會停止，請改用新名稱。

```bash
yolo segment train \
  model=yolo11n-pretrained-csar-init.pt \
  data=/path/to/data.yaml \
  epochs=100 imgsz=640 batch=8 device=0 \
  overlap_mask=False mask_ratio=4 amp=False \
  resume=False seed=0 name=test02-pretrained-csar
```

以上 epochs、batch、AMP 是示例；正式對照須與原版使用相同設定。不要再指定 `pretrained=yolo11n-seg.pt`，那會換回未重新映射的權重來源。也不要只用 test02 YAML 搭配原版預訓練，否則漏掉分割頭映射與 CSAR 的 identity 初始化。

資料類別數會由 trainer 覆蓋。若來源是 COCO 80 類、資料是 8 類，分類分支部分 tensors 因 shape 不同而重新初始化是正常的；box、mask coefficient 與 prototype 分支預期可完整沿用。準備階段「來源 tensors 全部複製」不表示改成 8 類後分類分支仍全部沿用。

## 檢查與比較

```bash
python -m pytest tests/test_yolo11_pretrained_csar.py --noconftest -o addopts= -q
```

測試不下載 checkpoint，以同一份本地原版 YAML 建立來源模型，驗證分割頭重新映射、初始預測一致、residual 可學習，以及 80→8 類重建時保留 box/mask/prototype 權重。

此修改所在的本機環境缺少 torch，僅完成 Python 語法與 YAML 結構檢查；上述動態測試、實際 COCO checkpoint 相容性、GPU 訓練及效果評估須在訓練環境執行。準備工具本身也會檢查實際 checkpoint 是否相容，若失敗不會輸出初始化權重。

比較原版 `yolo11n-seg.pt`、既有 test01、test02，固定 split、資料增強、訓練預算及推論閾值，記錄 Mask AP/Recall、D-with-R、D-without-R、誤報、顯存與推論延遲。若 test02 有收益，再單獨比較 AttentionResiduals 的加入方式。
