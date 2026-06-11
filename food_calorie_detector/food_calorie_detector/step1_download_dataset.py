# step1_download_dataset.py
# ============================================================
# 步驟一：使用 tensorflow_datasets 載入 Food-101
# 不需要註冊、不需要 API Key，直接執行即可！
# ============================================================

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# 設定：選擇你要辨識的 10 種食物
# ============================================================
SELECTED_FOODS = [
    "pizza",
    "ramen",
    "sushi",
    "hamburger",
    "dumplings",
    "fried_rice",
    "spring_rolls",
    "takoyaki",
    "edamame",
    "ice_cream",
]

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
DATA_DIR   = "data"
MODEL_DIR  = "models"
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 載入 Food-101（第一次執行會自動下載，約 4.6 GB）
# ============================================================
def load_food101():
    print("🔄 載入 Food-101 資料集（第一次執行需要下載，請耐心等待）...")

    (train_raw, test_raw), info = tfds.load(
        name="food101",
        split=["train", "validation"],
        as_supervised=True,
        with_info=True,
        data_dir=DATA_DIR,
    )

    all_class_names = info.features["label"].names
    print(f"✅ Food-101 載入完成，共 {len(all_class_names)} 種食物")

    # 取得選定食物的 label index
    selected_idx = []
    valid_foods  = []
    for food in SELECTED_FOODS:
        if food in all_class_names:
            selected_idx.append(all_class_names.index(food))
            valid_foods.append(food)
        else:
            print(f"⚠️  '{food}' 不在 Food-101 中，已略過")

    print(f"\n📋 使用的食物類別（共 {len(valid_foods)} 種）：")
    for i, f in enumerate(valid_foods):
        print(f"   {i:2d}. {f}")

    # 儲存類別名稱供後續步驟使用
    np.save(f"{MODEL_DIR}/class_names.npy", valid_foods)

    return train_raw, test_raw, valid_foods, selected_idx

# ============================================================
# 過濾 + 重新 mapping label（0~N-1）
# ============================================================
def filter_and_remap(dataset, selected_idx):
    idx_tensor = tf.constant(selected_idx, dtype=tf.int64)

    # 過濾：只保留選定類別
    def is_selected(image, label):
        return tf.reduce_any(tf.equal(label, idx_tensor))

    # 重新 mapping：原始 label → 0~N-1
    def remap_label(image, label):
        new_label = tf.argmax(tf.cast(tf.equal(idx_tensor, label), tf.int32))
        return image, new_label

    return dataset.filter(is_selected).map(remap_label, num_parallel_calls=tf.data.AUTOTUNE)

# ============================================================
# 影像前處理 + Data Augmentation（Week 14）
# ============================================================
def preprocess(image, label, augment=False):
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0

    if augment:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, 0.2)
        image = tf.image.random_contrast(image, 0.8, 1.2)
        image = tf.image.random_saturation(image, 0.8, 1.2)
        image = tf.image.rot90(image, tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32))

    return image, label

# ============================================================
# 建立最終 Dataset（可直接丟入 model.fit）
# ============================================================
def build_datasets():
    train_raw, test_raw, class_names, selected_idx = load_food101()

    print("\n🔄 過濾與前處理中...")

    train_ds = (
        filter_and_remap(train_raw, selected_idx)
        .map(lambda img, lbl: preprocess(img, lbl, augment=True),
             num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(2000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_ds = (
        filter_and_remap(test_raw, selected_idx)
        .map(lambda img, lbl: preprocess(img, lbl, augment=False),
             num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    print("✅ Dataset 建立完成！")
    return train_ds, test_ds, class_names

# ============================================================
# 預覽樣本圖片
# ============================================================
def preview_samples(train_ds, class_names, n=10):
    images, labels = next(iter(train_ds))
    plt.figure(figsize=(15, 4))
    for i in range(min(n, len(images))):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i].numpy())
        plt.title(class_names[labels[i].numpy()], fontsize=9)
        plt.axis("off")
    plt.suptitle("Food-101 Sample Images", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/sample_images.png", dpi=120)
    plt.show()
    print("📸 樣本圖片已儲存：results/sample_images.png")

# ============================================================
# 主程式
# ============================================================
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    train_ds, test_ds, class_names = build_datasets()
    preview_samples(train_ds, class_names)
    print(f"\n🎉 完成！共 {len(class_names)} 種食物類別：{class_names}")
    print("👉 接下來執行 step2_baseline_ml.py")
