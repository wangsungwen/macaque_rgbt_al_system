# Macaque RGB-T 雙模態偵測與主動學習系統 (Macaque RGB-T Active Learning System)

本專案專為果園環境設計，提供一套基於邊緣運算（Edge Computing）的台灣獼猴偵測、追蹤與自動驅離系統。系統結合了**可見光 (RGB)** 與**熱成像 (Thermal)** 雙鏡頭的優勢，並內建**主動學習 (Active Learning)** 機制，實現模型能力的持續迭代。

## ✨ 核心功能

* **雙模態影像融合推論**：融合 RGB 與 Thermal 訊號，克服複雜果園中的光影遮蔽與夜間盲點。
* **高魯棒性多目標追蹤 (BoT-SORT)**：整合相機運動補償 (CMC) 技術，大幅降低巡邏鏡頭晃動導致的 ID 跳變。
* **物理導向物理約束損失 (Physics-Guided Loss)**：
  * **幾何約束**：針對獼猴攀爬與站立的典型長寬比進行損失懲罰。
  * **熱變異數分析**：利用 RoI Align 分析熱像圖中的影像變異係數，有效區分「人體後腦勺」與「獼猴背部」。
* **邊緣端主動學習**：自動化評估不確定性樣本，並自動存入困難樣本集供後續標註整合。
* **雙軌制聯合優化**：一套兼顧原生 YOLO 極速推論與物理知識監督的「二階段微調」架構。

---

## 📂 專案目錄架構

```text
macaque_rgbt_al_system/
│
├── config/                     # 系統設定檔 (YAML)
├── data/                       # 資料集根目錄
│   ├── train/images/{rgb,thermal}
│   ├── al_hard_samples/        # 自動收集的困難樣本
│   └── dataset.py              # 同步雙模態 DataLoader 與 Collate 函數
│
├── models/                     
│   ├── physics_loss.py         # 物理裁判模組 (幾何長寬比 + 熱變異數)
│   └── weights/                # 存放 yolov12n.pt / yolov8n.pt 權重
│
├── tracking/                   # BoT-SORT / ByteTrack 追蹤演算法
├── active_learning/            # 主動學習核心策略
│
├── main.py                     # 全系統推論主程式
├── train.py                    # 整合物理約束的聯合優化訓練迴圈
├── create_dummy_data.py        # [診斷工具] 自動生成 5 組虛擬資料以驗證訓練流程
└── requirements.txt            # Python 環境依賴
```

---

## 🚀 快速上手 (訓練與部署)

### 1. 建立測試環境

若您是第一次部署，請先執行診斷工具以確認 PyTorch 與 YOLO 訓練管線是否正確連接：

```bash
# 生成測試用虛擬資料
python create_dummy_data.py

# 執行測試訓練 (預設 10 Epochs，自動相容 yolov8n.pt)
python train.py
```

### 2. 準備正式資料

將您標註好的果園雙模態資料放入：
* **RGB**: `data/train/images/rgb/*.jpg`
* **Thermal**: `data/train/images/thermal/*.jpg`
* **Labels**: `data/train/labels/*.txt` (YOLO 格式)

### 3. 修改超參數與啟動

在 `train.py` 中您可以自定義 `geo_weight` 與 `thermal_weight`。正式啟動物理約束聯合微調：

```bash
python train.py
```

---

## 🔄 技術細節：ReachableDict 與屬性橋接

為了將自定義的物理損失掛載進高度封裝的 `ultralytics` 架構中，系統實作了 `ReachableDict` 橋接器，確保損失函數在計算 `self.hyp.box` 或 `batch["bboxes"]` 時皆能順利運作，無須修改第三方庫源碼。

---

## �️ 未來擴充

- **多相機協同工作**：支援多台邊緣電腦透過 MQTT 同步獼猴位置。
* **夜間主動照明**：當 AL 觸發低光條件時，連動現場補光燈。
