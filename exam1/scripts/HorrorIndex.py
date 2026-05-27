import exam1.scripts.analisys as analisys
from scipy.stats import spearmanr, pearsonr
import numpy as np
import pandas as pd
import os
from math import sqrt

min_v = [float('inf')] * 5
max_v = [0.0] * 5
def norm(values: list[float | int], ind: int) -> list[float]:
    range_v = max_v[ind] - min_v[ind]
    if range_v == 0:
        return [0.0 for _ in values]
    return [(v - min_v[ind]) / range_v for v in values]

with open("scripts/weights.txt", "r", encoding="utf-8") as f:
    weights = f.read().strip().split()
    wn = float(weights[0])
    wr = float(weights[1])
    wc = float(weights[2])
    wp = float(weights[3])
    we = float(weights[4])

def horror_index_per_stanza(an: analisys.PoemAnalysis) -> list[float]:
    neg_n = norm([stanza.density_of_repeat_words() for stanza in an.stanzas], 0)
    rep_n = norm([stanza.density_of_key_words() for stanza in an.stanzas], 1)
    cv_n = norm([stanza.cv() for stanza in an.stanzas], 2)
    pause_n = norm([stanza.pause_density() for stanza in an.stanzas], 3)
    exclam_n = norm([stanza.exclamation_count() for stanza in an.stanzas], 4)

    hips = [
        wn*n + wr*r + wc*c + wp*p + we*e
        for n, r, c, p, e in zip(neg_n, rep_n, cv_n, pause_n, exclam_n)
    ]
    return hips

def horror_index(an: analisys.PoemAnalysis) -> float:
    hips = horror_index_per_stanza(an)
    hip = sum(hips) / len(hips)
    return hip

def run_horror_index_analysis(data: dict[str, analisys.PoemAnalysis], time: str):
    for text, poem_analysis in data.items():
        an = poem_analysis
        neg_n = [stanza.density_of_repeat_words() for stanza in an.stanzas]
        rep_n = [stanza.density_of_key_words() for stanza in an.stanzas]
        cv_n = [stanza.cv() for stanza in an.stanzas]
        pause_n = [stanza.pause_density() for stanza in an.stanzas]
        exclam_n = [stanza.exclamation_count() for stanza in an.stanzas]
        min_v[0] = min(min_v[0], min(neg_n))
        min_v[1] = min(min_v[1], min(rep_n))
        min_v[2] = min(min_v[2], min(cv_n))
        min_v[3] = min(min_v[3], min(pause_n))
        min_v[4] = min(min_v[4], min(exclam_n))
        max_v[0] = max(max_v[0], max(neg_n))
        max_v[1] = max(max_v[1], max(rep_n))
        max_v[2] = max(max_v[2], max(cv_n))
        max_v[3] = max(max_v[3], max(pause_n))
        max_v[4] = max(max_v[4], max(exclam_n))

    main: analisys.PoemAnalysis = data["Эдгар Аллан По"]
    neg_main = [stanza.density_of_repeat_words() for stanza in main.stanzas]
    rep_main = [stanza.density_of_key_words() for stanza in main.stanzas]
    cvp_main = [stanza.cv() for stanza in main.stanzas]
    pau_main = [stanza.pause_density() for stanza in main.stanzas]

    sims = []
    horr = []
    rows = []

    stanzas = [[] for _ in range(18)]
    for text, an in data.items():
        neg_n = [stanza.density_of_repeat_words() for stanza in an.stanzas]
        rep_n = [stanza.density_of_key_words() for stanza in an.stanzas]
        cvp_n = [stanza.cv() for stanza in an.stanzas]
        pau_n = [stanza.pause_density() for stanza in an.stanzas]
        hor_n = horror_index(an)

        srv = [stanza.rep_words_count() for stanza in an.stanzas]

        rho_neg, _ = spearmanr(neg_main, neg_n)
        rho_rep, _ = spearmanr(rep_main, rep_n)
        rho_cvp, _ = spearmanr(cvp_main, cvp_n)
        rho_pau, _ = spearmanr(pau_main, pau_n)

        sim = (rho_neg + rho_rep + rho_cvp + rho_pau) / 4
        if text != "Эдгар Аллан По": 
            sims.append(sim)
            horr.append(hor_n)

        row = {
            "Author": text,
            "HorrorIndex": f"{hor_n:.3f}",
            "Similarity": f"{sim:.3f}",
            "NegFreq": f"{np.mean(neg_n):.3f}",
            "RepFreq": f"{np.mean(rep_n):.3f}",
            "CV": f"{np.mean(cvp_n):.3f}",
            "PauseDensity": f"{np.mean(pau_n):.3f}",
            "ExclamFreq": f"{np.mean([stanza.exclamation_count() for stanza in an.stanzas]):.3f}",
            "SRV": f"{sqrt(sum([i**2 for i in srv])/len(srv)):.3f}"
        }

        for stanza_index, stanza in enumerate(an.stanzas):
            dt = {
                "Author": text,
                "HorrorIndex": float(f"{horror_index_per_stanza(an)[stanza_index]:.3f}"),
                "NegFreq": float(f"{stanza.density_of_repeat_words():.3f}"),
                "RepFreq": float(f"{stanza.density_of_key_words():.3f}"),
                "CV": float(f"{stanza.cv():.3f}"),
                "PauseDensity": float(f"{stanza.pause_density():.3f}"),
                "ExclamFreq": float(f"{stanza.exclamation_count():.3f}"),
            }
            stanzas[stanza_index].append(dt)
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(f"tables/{time}", exist_ok=True)
    df = df.sort_values(by="HorrorIndex", ascending=False)
    df.to_csv(f"tables/{time}/general.csv", index=False, encoding="utf-8")
    print("[HI] Новая информация сохранена в tables/general.csv")
    for i, stanza_data in enumerate(stanzas):
        df_stanza = pd.DataFrame(stanza_data)
        df_stanza = df_stanza.sort_values(by="HorrorIndex", ascending=False)
        df_stanza.to_csv(f"tables/{time}/stanza_{i+1}.csv", index=False, encoding="utf-8")
        print(f"[HI] Новая информация для строфы {i+1} сохранён в tables/{time}/stanza_{i+1}.csv")
        
    r, p = pearsonr(sims, horr)
    # print(f"Pearson r = {r:.3f}, p = {p:.4f}")
    # if (p < 0.05):
    #     print("        ^ довольно ^ значимый результат")
    
    return r, p