# utils/calorie_db.py
# 食物卡路里資料庫（每100g或每份）

CALORIE_DB = {
    "bubble_tea":         {"name_zh": "珍珠奶茶",   "calories": 450, "unit": "杯"},
    "chicken_cutlet":     {"name_zh": "雞排",        "calories": 380, "unit": "份"},
    "bento":              {"name_zh": "便當",        "calories": 650, "unit": "個"},
    "ramen":              {"name_zh": "拉麵",        "calories": 550, "unit": "碗"},
    "dumpling":           {"name_zh": "水餃",        "calories": 300, "unit": "10顆"},
    "salad":              {"name_zh": "沙拉",        "calories": 150, "unit": "份"},
    "hamburger":          {"name_zh": "漢堡",        "calories": 500, "unit": "個"},
    "sushi":              {"name_zh": "壽司",        "calories": 350, "unit": "6貫"},
    "pizza":              {"name_zh": "披薩",        "calories": 285, "unit": "片"},
    "braised_pork_rice":  {"name_zh": "滷肉飯",      "calories": 480, "unit": "碗"},
}

CLASS_NAMES = list(CALORIE_DB.keys())

def get_calorie_info(food_key):
    return CALORIE_DB.get(food_key, {"name_zh": "未知", "calories": 0, "unit": ""})
