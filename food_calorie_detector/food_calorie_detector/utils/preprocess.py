# utils/preprocess.py
import cv2
import numpy as np

IMG_SIZE = (224, 224)

def preprocess_image(img, target_size=IMG_SIZE):
    """將影像前處理成模型輸入格式"""
    img_resized = cv2.resize(img, target_size)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype("float32") / 255.0
    return np.expand_dims(img_norm, axis=0)

def draw_prediction(frame, food_name_zh, calories, unit, confidence):
    """在畫面上繪製預測結果"""
    h, w = frame.shape[:2]

    # 半透明背景框
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    if confidence > 0.65:
        text1 = f"{food_name_zh}  {calories} kcal / {unit}"
        text2 = f"信心度: {confidence*100:.1f}%"
        color = (0, 255, 100)
    else:
        text1 = "請將食物對準畫面中央..."
        text2 = f"信心度: {confidence*100:.1f}%"
        color = (0, 165, 255)

    cv2.putText(frame, text1, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, text2, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # 中央十字準心
    cx, cy = w // 2, h // 2
    cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 1)
    cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 1)

    return frame
