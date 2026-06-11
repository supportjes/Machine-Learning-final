# step2_baseline_ml.py
# ============================================================
# 步驟二：傳統 ML Baseline 比較
# KNN、Logistic Regression、SVM、Random Forest（Week 5, 7）
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, time
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RESULTS_DIR = "results"
MODEL_DIR   = "models"
IMG_SIZE    = (64, 64)   # 傳統ML用較小解析度，加快速度
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# 從 Food-101 載入並攤平成傳統ML格式
# ============================================================
def load_flat_data():
    class_names = list(np.load(f"{MODEL_DIR}/class_names.npy", allow_pickle=True))
    selected_idx = []
    all_names_ds = tfds.load("food101", split="train", as_supervised=False, data_dir="data")
    # 取得 info
    _, info = tfds.load("food101", split="train", as_supervised=True,
                        with_info=True, data_dir="data")
    all_class_names = info.features["label"].names
    selected_idx = [all_class_names.index(f) for f in class_names if f in all_class_names]

    print(f"📂 載入資料（解析度 {IMG_SIZE}，類別：{class_names}）...")

    def collect_split(split_name):
        raw = tfds.load("food101", split=split_name, as_supervised=True, data_dir="data")
        idx_tensor = tf.constant(selected_idx, dtype=tf.int64)

        X, y = [], []
        for image, label in raw:
            if not tf.reduce_any(tf.equal(label, idx_tensor)).numpy():
                continue
            img = tf.image.resize(image, IMG_SIZE).numpy() / 255.0
            new_label = int(np.argmax(np.array(selected_idx) == label.numpy()))
            X.append(img.flatten())
            y.append(new_label)
        return np.array(X), np.array(y)

    print("  載入訓練集...")
    X_train, y_train = collect_split("train")
    print("  載入測試集...")
    X_test,  y_test  = collect_split("validation")
    print(f"✅ 訓練: {X_train.shape}, 測試: {X_test.shape}")
    return X_train, X_test, y_train, y_test, class_names

# ============================================================
# 訓練與評估
# ============================================================
def train_and_evaluate(clf, name, X_train, X_test, y_train, y_test, class_names):
    print(f"\n🔄 訓練 {name}...")
    t0 = time.time()
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ {name} 準確率: {acc*100:.2f}%  (訓練時間: {elapsed:.1f}s)")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # 混淆矩陣
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.title(f"{name} — Confusion Matrix")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_{name.replace(' ','_')}.png", dpi=120)
    plt.close()
    return acc

# ============================================================
# 主程式
# ============================================================
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, class_names = load_flat_data()

    results = {}
    results["KNN (k=5)"]           = train_and_evaluate(
        KNeighborsClassifier(n_neighbors=5), "KNN (k=5)",
        X_train, X_test, y_train, y_test, class_names)

    results["Logistic Regression"] = train_and_evaluate(
        LogisticRegression(max_iter=1000, C=1.0), "Logistic Regression",
        X_train, X_test, y_train, y_test, class_names)

    results["SVM (RBF)"]           = train_and_evaluate(
        SVC(kernel='rbf', C=10, gamma='scale'), "SVM (RBF)",
        X_train, X_test, y_train, y_test, class_names)

    results["Random Forest"]       = train_and_evaluate(
        RandomForestClassifier(n_estimators=100, random_state=42), "Random Forest",
        X_train, X_test, y_train, y_test, class_names)

    # 比較長條圖
    plt.figure(figsize=(8, 5))
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    bars = plt.bar(results.keys(), [v*100 for v in results.values()], color=colors)
    plt.ylabel("Accuracy (%)"); plt.title("Traditional ML Baseline Comparison")
    plt.xticks(rotation=10); plt.ylim(0, 100)
    for bar, v in zip(bars, results.values()):
        plt.text(bar.get_x() + bar.get_width()/2, v*100 + 1,
                 f"{v*100:.1f}%", ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/baseline_comparison.png", dpi=120)
    plt.show()

    np.save(f"{RESULTS_DIR}/baseline_results.npy", results)
    print(f"\n📊 比較圖已儲存：{RESULTS_DIR}/baseline_comparison.png")
    print("👉 接下來執行 step3_train_cnn.py")
