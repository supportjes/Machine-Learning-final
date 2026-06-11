# 🍱 食物辨識與卡路里估算系統
**機器學習期末專題**

---

## 📌 專題簡介

使用影像辨識技術，透過 Webcam 即時辨識食物種類並顯示卡路里資訊。
涵蓋傳統 ML（KNN、SVM、Random Forest）與深度學習（LeNet、MiniVGGNet、MobileNetV2）的完整比較。

---

## 🗂️ 專案結構

```
food_calorie_detector/
├── step1_download_dataset.py   # 從 Roboflow 下載資料集
├── step2_baseline_ml.py        # 傳統 ML baseline（Week 5, 7）
├── step3_train_cnn.py          # CNN 模型訓練（Week 10-14）
├── step4_compare_all.py        # 所有模型比較圖
├── step5_webcam_demo.py        # Webcam 即時 Demo
├── utils/
│   ├── calorie_db.py           # 卡路里資料庫
│   └── preprocess.py           # 影像前處理工具
├── data/                       # 資料集（下載後放這裡）
├── models/                     # 訓練好的模型
├── results/                    # 結果圖表
└── requirements.txt
```

---

## 🚀 執行步驟

### 1. 安裝套件
```bash
pip install -r requirements.txt
```

### 2. 載入資料集（不需要註冊！）
直接執行，會自動從官方下載 Food-101（約 4.6 GB，第一次需要等）：
```bash
python step1_download_dataset.py
```
> 💡 建議在 **Google Colab** 執行，速度更快且有免費 GPU

### 3. 傳統 ML Baseline
```bash
python step2_baseline_ml.py
```

### 4. 訓練 CNN 模型
```bash
python step3_train_cnn.py
```
> 建議使用 GPU（Google Colab 可免費使用）

### 5. 彙整比較結果
```bash
python step4_compare_all.py
```

### 6. 執行 Webcam Demo 🎉
```bash
python step5_webcam_demo.py
```
- 按 `Q` 離開
- 按 `S` 截圖儲存

---

## 📊 課程內容對應

| 週次 | 內容 | 專題對應 |
|------|------|---------|
| Week 2 | OpenCV 開發環境 | Webcam 即時推論 |
| Week 4 | 影像分類 Pipeline | 完整 ML Pipeline |
| Week 5 | KNN、SVM | Baseline 比較 |
| Week 7 | Random Forest | Baseline 比較 |
| Week 8 | SGD 優化 | CNN 訓練優化器 |
| Week 10 | CNN 基礎、Backprop | CNN 模型架構 |
| Week 11 | Batch Normalization | MiniVGGNet 中使用 |
| Week 12 | LeNet、MiniVGGNet | 兩個模型直接實作 |
| Week 13 | LR Scheduler、Overfitting | 訓練曲線分析 |
| Week 14 | Out-of-the-box CNN、Data Augmentation | MobileNetV2 遷移學習 |

---

## 🍽️ 支援食物類別（預設）

| 英文 key | 中文 | 卡路里 |
|---------|------|--------|
| bubble_tea | 珍珠奶茶 | 450 kcal/杯 |
| chicken_cutlet | 雞排 | 380 kcal/份 |
| bento | 便當 | 650 kcal/個 |
| ramen | 拉麵 | 550 kcal/碗 |
| dumpling | 水餃 | 300 kcal/10顆 |
| salad | 沙拉 | 150 kcal/份 |
| hamburger | 漢堡 | 500 kcal/個 |
| sushi | 壽司 | 350 kcal/6貫 |
| pizza | 披薩 | 285 kcal/片 |
| braised_pork_rice | 滷肉飯 | 480 kcal/碗 |

> 可在 `utils/calorie_db.py` 中新增或修改食物類別

---

## 💡 加分項目建議

- [ ] Grad-CAM 視覺化（顯示模型關注區域）
- [ ] 混淆矩陣分析各類別準確率
- [ ] 加入每日卡路里累計功能
- [ ] 部署到手機（TFLite）

---

## 📦 推薦 Roboflow 資料集

搜尋關鍵字：
- `food classification`
- `food detection`
- `taiwanese food`
- `asian food`
