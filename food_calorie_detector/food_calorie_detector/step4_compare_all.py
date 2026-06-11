# step4_compare_all.py
# ============================================================
# 步驟四：彙整所有模型比較結果（傳統ML vs CNN）
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"

def plot_all_comparison():
    # 載入結果
    baseline = np.load(f"{RESULTS_DIR}/baseline_results.npy", allow_pickle=True).item()
    cnn      = np.load(f"{RESULTS_DIR}/cnn_results.npy",      allow_pickle=True).item()

    all_results = {**baseline, **cnn}

    names  = list(all_results.keys())
    accs   = [v * 100 for v in all_results.values()]
    colors = ['#4C72B0'] * len(baseline) + ['#DD8452'] * len(cnn)

    plt.figure(figsize=(11, 5))
    bars = plt.bar(names, accs, color=colors)
    plt.ylabel("Accuracy (%)")
    plt.title("Traditional ML vs Deep Learning — Food Classification")
    plt.xticks(rotation=15, ha='right')
    plt.ylim(0, 105)

    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width()/2,
                 acc + 0.8, f"{acc:.1f}%", ha='center', fontsize=9)

    # 圖例
    from matplotlib.patches import Patch
    legend = [Patch(color='#4C72B0', label='Traditional ML'),
              Patch(color='#DD8452', label='Deep Learning (CNN)')]
    plt.legend(handles=legend)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/final_comparison.png", dpi=150)
    plt.show()
    print(f"✅ 最終比較圖已儲存：{RESULTS_DIR}/final_comparison.png")

if __name__ == "__main__":
    plot_all_comparison()
