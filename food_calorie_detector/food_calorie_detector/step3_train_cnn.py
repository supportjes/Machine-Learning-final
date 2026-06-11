# step3_train_cnn.py
# ============================================================
# 步驟三：CNN 模型訓練
# LeNet → MiniVGGNet → MobileNetV2（遷移學習）
# 含 Data Augmentation、Learning Rate Scheduler、Checkpointing
# 對應 Week 10, 11, 12, 13, 14
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, EarlyStopping

MODEL_DIR   = "models"
RESULTS_DIR = "results"
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 30
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# 載入 Dataset（從 step1 建立的 class_names）
# ============================================================
def load_datasets():
    class_names  = list(np.load(f"{MODEL_DIR}/class_names.npy", allow_pickle=True))
    NUM_CLASSES  = len(class_names)

    _, info = tfds.load("food101", split="train", as_supervised=True,
                        with_info=True, data_dir="data")
    all_class_names = info.features["label"].names
    selected_idx    = [all_class_names.index(f) for f in class_names]
    idx_tensor      = tf.constant(selected_idx, dtype=tf.int64)

    def filter_remap(image, label):
        return tf.reduce_any(tf.equal(label, idx_tensor))

    def remap(image, label):
        new_label = tf.argmax(tf.cast(tf.equal(idx_tensor, label), tf.int32))
        return image, new_label

    def preprocess_aug(image, label):
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, 0.2)
        image = tf.image.random_contrast(image, 0.8, 1.2)
        return image, label

    def preprocess(image, label):
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    train_raw = tfds.load("food101", split="train",      as_supervised=True, data_dir="data")
    val_raw   = tfds.load("food101", split="validation", as_supervised=True, data_dir="data")

    train_ds = (train_raw.filter(filter_remap).map(remap)
                .map(preprocess_aug, num_parallel_calls=tf.data.AUTOTUNE)
                .shuffle(2000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    val_ds   = (val_raw.filter(filter_remap).map(remap)
                .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    return train_ds, val_ds, class_names, NUM_CLASSES

# ============================================================
# 模型架構
# ============================================================
def build_lenet(num_classes):
    """LeNet（Week 12）"""
    return models.Sequential([
        layers.Conv2D(6, (5,5), activation='tanh', input_shape=(224,224,3)),
        layers.AveragePooling2D(),
        layers.Conv2D(16, (5,5), activation='tanh'),
        layers.AveragePooling2D(),
        layers.Flatten(),
        layers.Dense(120, activation='tanh'),
        layers.Dense(84,  activation='tanh'),
        layers.Dense(num_classes, activation='softmax'),
    ], name="LeNet")

def build_minivggnet(num_classes):
    """MiniVGGNet with Batch Normalization（Week 11, 12）"""
    return models.Sequential([
        layers.Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(224,224,3)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ], name="MiniVGGNet")

def build_mobilenet(num_classes):
    """MobileNetV2 遷移學習（Week 14: Out-of-the-box CNN）"""
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return Model(base.input, out, name="MobileNetV2")

# ============================================================
# 訓練
# ============================================================
def train_model(model, model_name, train_ds, val_ds):
    print(f"\n{'='*55}")
    print(f"🔄 訓練 {model_name}")
    print(f"{'='*55}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,    # Week 13
                          patience=4, min_lr=1e-6, verbose=1),
        ModelCheckpoint(f"{MODEL_DIR}/{model_name}_best.h5", # Week 13
                        monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=8,        # 防 Overfitting
                      restore_best_weights=True, verbose=1),
    ]

    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=EPOCHS, callbacks=callbacks)

    plot_history(history, model_name)
    _, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\n✅ {model_name} 驗證準確率: {val_acc*100:.2f}%")
    return val_acc

def plot_history(history, model_name):
    """訓練曲線（展示 Overfitting/Underfitting，Week 13）"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history['accuracy'],     label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title(f"{model_name} — Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history['loss'],     label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title(f"{model_name} — Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/history_{model_name}.png", dpi=120)
    plt.close()

# ============================================================
# 主程式
# ============================================================
if __name__ == "__main__":
    train_ds, val_ds, class_names, NUM_CLASSES = load_datasets()
    print(f"📋 訓練類別（{NUM_CLASSES} 種）：{class_names}")

    cnn_results = {}
    cnn_results["LeNet"]       = train_model(build_lenet(NUM_CLASSES),      "LeNet",       train_ds, val_ds)
    cnn_results["MiniVGGNet"]  = train_model(build_minivggnet(NUM_CLASSES), "MiniVGGNet",  train_ds, val_ds)
    cnn_results["MobileNetV2"] = train_model(build_mobilenet(NUM_CLASSES),  "MobileNetV2", train_ds, val_ds)

    # 比較圖
    plt.figure(figsize=(7, 4))
    bars = plt.bar(cnn_results.keys(), [v*100 for v in cnn_results.values()],
                   color=['#4C72B0', '#DD8452', '#55A868'])
    plt.ylabel("Validation Accuracy (%)"); plt.title("CNN Models Comparison")
    plt.ylim(0, 100)
    for bar, v in zip(bars, cnn_results.values()):
        plt.text(bar.get_x() + bar.get_width()/2, v*100 + 1,
                 f"{v*100:.1f}%", ha='center')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/cnn_comparison.png", dpi=120)
    plt.show()

    np.save(f"{RESULTS_DIR}/cnn_results.npy", cnn_results)
    print("✅ 所有模型訓練完成！最佳模型儲存於 models/")
    print("👉 接下來執行 step4_compare_all.py")
