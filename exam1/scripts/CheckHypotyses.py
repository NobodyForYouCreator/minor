import exam1.scripts.analisys as analisys
from scipy.stats import kruskal, spearmanr
import numpy as np
import pandas as pd
import os


def run_test_analysis(data: dict[str, analisys.PoemAnalysis], H1_res: list[float], time: str):
    results = {}
    neg_group = []
    rep_group = []
    labels = []
    results["H1_Pearson_r"] = H1_res[0]
    results["H1_Pearson_p"] = H1_res[1]

    for text, poem_analysis in data.items():
        an = poem_analysis
        neg_n = [stanza.density_of_repeat_words() for stanza in an.stanzas]
        rep_n = [stanza.density_of_key_words() for stanza in an.stanzas]
        neg_group.append(neg_n)
        rep_group.append(rep_n)
        labels.append(text)

    H_neg, p_neg = kruskal(*neg_group)
    H_rep, p_rep = kruskal(*rep_group)

    results["H2_KW_H_NegFreq"] = H_neg
    results["H2_KW_p_NegFreq"] = p_neg
    results["H2_KW_H_RepeatFreq"] = H_rep
    results["H2_KW_p_RepeatFreq"] = p_rep

    for name, an in data.items():
        cv_vals = [st.cv() for st in an.stanzas]
        rep_vals = [st.density_of_key_words() for st in an.stanzas]
        rho, p = spearmanr(cv_vals, rep_vals)
        if rho != rho:
            rho, p = 0.0, 1.0
        results[f"H3_Spearman_r_{name}"] = rho
        results[f"H3_Spearman_p_{name}"] = p

    df_metrics = pd.read_csv(f"tables/{time}/general.csv", encoding="utf-8")
    target = df_metrics["HorrorIndex"]

    for col in ["Similarity", "NegFreq", "RepFreq", "CV", "PauseDensity", "ExclamFreq", "SRV"]:
        rho, p = spearmanr(target, df_metrics[col], nan_policy="omit")
        results[f"H4_Spearman_r_{col}"] = 0.0 if np.isnan(rho) else rho
        results[f"H4_Spearman_p_{col}"] = 1.0 if np.isnan(p) else p

    df = pd.DataFrame([results])
    os.makedirs(f"tables/{time}", exist_ok=True)
    df.to_csv(f"tables/{time}/stats_summary.csv", index=False, float_format="%.3f", encoding="utf-8")
    print(f"[CH] Результаты проверки гипотез сохранены в tables/{time}/stats_summary.csv")