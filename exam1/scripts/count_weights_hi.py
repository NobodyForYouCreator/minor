import matplotlib.pyplot as plt
import exam1.scripts.analisys as analisys
from scipy.stats import spearmanr, pearsonr
import numpy as np

texts_for_analysis = [
    "Эдгар_Аллан_По",
    "Бальмонт_К!А!",
    "Брюсов_В!Я!",
    "Уманец_Л!И!",
    "Жаботинский_В!Е!",
    "Пальмин_Л!И!",
    "Мережковский_Д!С!"
]

min_v = [float('inf')] * 5
max_v = [0.0] * 5
def norm(values: list[float | int], ind: int) -> list[float]:
    range_v = max_v[ind] - min_v[ind]
    if range_v == 0:
        return [0.0 for _ in values]
    return [(v - min_v[ind]) / range_v for v in values]

data: dict[str, analisys.PoemAnalysis] = {}

for text in texts_for_analysis:
    with open(f"texts/{text}.txt", "r", encoding="utf-8") as f:
        content = f.read()
        is_russian = not text.startswith("Эдгар")
        poem_analysis = analisys.PoemAnalysis(content, is_russian)
        ind = 0
        an = poem_analysis
        poem_analysis.analyze()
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
        
        text = text.replace("_", " ").replace("!",".")
        data[text] = poem_analysis

# cv_vals = [i.cv() for i in poem_analysis.stanzas]
# rep = poem_analysis.dorws

# rho, p = spearmanr(cv_vals, rep)
# print(f"{text} rho = {rho:.3f}, p = {p:.4f}")

main: analisys.PoemAnalysis = data["Эдгар Аллан По"]
neg_main = [stanza.density_of_repeat_words() for stanza in main.stanzas]
rep_main = [stanza.density_of_key_words() for stanza in main.stanzas]
cvp_main = [stanza.cv() for stanza in main.stanzas]
pau_main = [stanza.pause_density() for stanza in main.stanzas]

sims = []
horr = []
for text, an in data.items():
    if text == "Эдгар Аллан По":
        continue
    neg_n = [stanza.density_of_repeat_words() for stanza in an.stanzas]
    rep_n = [stanza.density_of_key_words() for stanza in an.stanzas]
    cvp_n = [stanza.cv() for stanza in an.stanzas]
    pau_n = [stanza.pause_density() for stanza in an.stanzas]
    rho_neg, _ = spearmanr(neg_main, neg_n)
    rho_rep, _ = spearmanr(rep_main, rep_n)
    rho_cvp, _ = spearmanr(cvp_main, cvp_n)
    rho_pau, _ = spearmanr(pau_main, pau_n)

    sim = (rho_neg + rho_rep + rho_cvp + rho_pau) / 4
    sims.append(sim)

def horror_index_poem_with(an: analisys.PoemAnalysis, w) -> list[float]:
    neg_n = norm([stanza.density_of_repeat_words() for stanza in an.stanzas], 0)
    rep_n = norm([stanza.density_of_key_words() for stanza in an.stanzas], 1)
    cv_n = norm([stanza.cv() for stanza in an.stanzas], 2)
    pause_n = norm([stanza.pause_density() for stanza in an.stanzas], 3)
    exclam_n = norm([stanza.exclamation_count() for stanza in an.stanzas], 4)
    wn, wr, wc, wp, we = w
    hips = [
        wn*n + wr*r + wc*c + wp*p + we*e
        for n, r, c, p, e in zip(neg_n, rep_n, cv_n, pause_n, exclam_n)
    ]
    return hips

def horror_index_w(an: analisys.PoemAnalysis, w) -> float:
    hips = horror_index_poem_with(an, w)
    hip = sum(hips) / len(hips)
    return hip

best = (-1.0, None, 1.0)

c = 0
oqk = 20
for wn in np.linspace(0.01, 0.9, oqk):
    for wr in np.linspace(0.1, 0.9, oqk):
        for wc in np.linspace(0.01, 0.9, oqk):
            for wp in np.linspace(0.01, 0.2, oqk):
                c+=1
                print(f"\r{c}/{oqk**4}", flush=True, end="")
                we = 1.0 - (wn + wr + wc + wp)
                if we > 0.99 or we < 0.0: continue
                W = np.array([wn, wr, wc, wp, we])
                hi = [horror_index_w(an, W) for k, an in data.items() if k != "Эдгар Аллан По"]
                # print(len(hi))
                # print(len(sims))
                r, p = pearsonr(hi, sims)
                if p < best[2]:
                    best = (r, W, p)


print(f"\nBest weights: {best[1]}, Pearson r = {best[0]:.3f}", best[2])
with open("scripts/weights.txt", "w", encoding="utf-8") as f:
    f.write(f"{' '.join([str(i) for i in best[1]])}")
# r, p = pearsonr(sims, horr)
# print(f"Overall Pearson r = {r:.3f}, p = {p:.4f}")
# for s, h in zip(sims, horr):
#     print(f"{s:.3f} -> {h:.3f}")