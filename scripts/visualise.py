import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import spearmanr

def _spearman_table(df, target_col, feature_cols):
    rows = []
    y = df[target_col].astype(float).values
    for col in feature_cols:
        x = df[col].astype(float).values
        rho, p = spearmanr(x, y, nan_policy="omit")
        rows.append({"feature": col, "rho": float(rho), "p": float(p)})
    out = pd.DataFrame(rows).sort_values("rho", ascending=False).reset_index(drop=True)
    return out

def run(time: str):
    os.makedirs(f"plots/{time}", exist_ok=True)
    os.makedirs(f"tables/{time}", exist_ok=True)

    df = pd.read_csv(f"tables/{time}/general.csv")

    mask = df["Author"] != "Эдгар Аллан По"
    df_no_poe = df.loc[mask].copy()

    x = df_no_poe["Similarity"].astype(float).values
    y = df_no_poe["HorrorIndex"].astype(float).values
    authors = df_no_poe["Author"].tolist()

    if len(x) >= 2:
        m, b = np.polyfit(x, y, 1)
    else:
        m, b = 0.0, float(np.nan)

    plt.figure(figsize=(6,4))
    plt.scatter(x, y, s=50)
    if not np.isnan(b):
        plt.plot(x, m*x + b, linewidth=1)
    for a, s, h in zip(authors, x, y):
        plt.text(s + 0.004, h + 0.004, a.split()[0], fontsize=8)
    plt.xlabel("SimilarityScore")
    plt.ylabel("HorrorIndex")
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(f"plots/{time}/hi_vs_similarity.png", dpi=200)
    print(f"[VI] График HorrorIndex vs Similarity сохранён в plots/{time}/hi_vs_similarity.png")

    d = df_no_poe.sort_values("HorrorIndex", ascending=False)
    plt.figure(figsize=(7,4))
    plt.bar(d["Author"], d["HorrorIndex"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("HorrorIndex")
    plt.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(f"plots/{time}/hi_by_translator.png", dpi=200)
    print(f"[VI] График HorrorIndex по переводчикам сохранён в plots/{time}/hi_by_translator.png")

    cols = ["HorrorIndex","Similarity","NegFreq","RepFreq","CV","PauseDensity","ExclamFreq"]
    if "SRV" in df_no_poe.columns:
        cols.append("SRV")

    c = df_no_poe[cols].astype(float).corr()

    plt.figure(figsize=(6,5))
    plt.imshow(c, vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
    plt.yticks(range(len(cols)), cols)
    plt.tight_layout()
    plt.savefig(f"plots/{time}/corr_heatmap.png", dpi=200)
    print(f"[VI] Тепловая карта корреляций сохранена в plots/{time}/corr_heatmap.png")

    features = ["Similarity","NegFreq","RepFreq","CV","PauseDensity","ExclamFreq"]
    if "SRV" in df_no_poe.columns:
        features.append("SRV")

    h4 = _spearman_table(df_no_poe, "HorrorIndex", features)
    h4.to_csv(f"tables/{time}/h4_spearman.csv", index=False, encoding="utf-8", float_format="%.3f")
    print(f"[ST] Таблица Spearman(HorrorIndex, ·) сохранена в tables/{time}/h4_spearman.csv")

    plt.figure(figsize=(7,4))
    plt.bar(h4["feature"], h4["rho"])
    for i, (rho, p) in enumerate(zip(h4["rho"], h4["p"])):
        txt = f"ρ={rho:.2f}\np={p:.3f}"
        plt.text(i, rho + (0.02 if rho >= 0 else -0.06), txt, ha="center", va="bottom" if rho>=0 else "top", fontsize=8)
    plt.axhline(0, linewidth=1)
    plt.ylabel("Spearman ρ with HorrorIndex")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"plots/{time}/h4_spearman_bar.png", dpi=200)
    print(f"[VI] Bar-plot Spearman(HorrorIndex, ·) сохранён в plots/{time}/h4_spearman_bar.png")
