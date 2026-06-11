# step5_webcam_demo.py
# ============================================================
# 步驟五：Webcam 即時食物辨識 Demo
# 按 Q 離開，按 S 截圖儲存
# ============================================================

import cv2
import numpy as np
import tensorflow as tf
import os
from utils.calorie_db import get_calorie_info, CLASS_NAMES
from utils.preprocess import preprocess_image, draw_prediction

MODEL_PATH  = "models/MobileNetV2_best.h5"   # 使用最佳模型
SAVED_DIR   = "results/screenshots"
os.makedirs(SAVED_DIR, exist_ok=True)

def run_demo():
    print("🔄 載入模型...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # 使用訓練時的 class_names（與 Roboflow 資料集一致）
    class_names_file = "models/class_names.npy"
    if os.path.exists(class_names_file):
        class_names = list(np.load(class_names_file, allow_pickle=True))
    else:
        class_names = CLASS_NAMES

    print(f"✅ 模型載入完成，辨識類別：{class_names}")
    print("📷 開啟攝影機... 按 Q 離開，按 S 截圖")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 無法開啟攝影機！")
        return

    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 預測
        input_img = preprocess_image(frame)
        pred = model.predict(input_img, verbose=0)[0]
        confidence = float(pred.max())
        food_key   = class_names[pred.argmax()]
        info       = get_calorie_info(food_key)

        # 繪製結果
        frame = draw_prediction(
            frame,
            info["name_zh"],
            info["calories"],
            info["unit"],
            confidence
        )

        cv2.imshow("🍱 Food Calorie Detector  |  Q: 離開  S: 截圖", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_count += 1
            path = f"{SAVED_DIR}/screenshot_{screenshot_count:03d}.jpg"
            cv2.imwrite(path, frame)
            print(f"📸 截圖已儲存：{path}")

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Demo 結束")

if __name__ == "__main__":
    run_demo()
