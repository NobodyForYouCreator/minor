import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import textlib


sw_path = Path(__file__).parent / "stopwords.txt"
STOPWORDS = set(sw_path.read_text(encoding="utf-8").split())

NAME_TOKENS = {
    "adalana",
    "allen",
    "arthur",
    "bill",
    "billy",
    "danny",
    "david",
    "kevin",
    "milligan",
    "philip",
    "phillip",
    "ragen",
    "tommy",
    "william",
}

N_MFW_LDA = 10
SEGMENT_SIZE = 200

COLORS = {
    "allen": "#e6194b",
    "arthur": "#3cb44b",
    "billy": "#4363d8",
    "ragen": "#f58231",
    "tommy": "#911eb4",
}
MARKERS = {"allen": "o", "arthur": "s", "billy": "^", "ragen": "D", "tommy": "P"}


def g2(a, b, c, d):
    n = a + b + c + d
    observed = [a, b, c, d]
    expected = [
        (a + b) * (a + c) / n,
        (a + b) * (b + d) / n,
        (c + d) * (a + c) / n,
        (c + d) * (b + d) / n,
    ]
    result = 0.0
    for o, e in zip(observed, expected):
        if o > 0 and e > 0:
            result += o * math.log(o / e)
    return 2 * result


def run_primary():
    quotes = textlib.load_quotes()

    toks = defaultdict(list)
    content = defaultdict(list)
    lengths = defaultdict(list)

    for row in quotes:
        sp = row["final_speaker"]
        t = textlib.tokenize(row["quote"])
        c = [w for w in t if w not in STOPWORDS and w not in NAME_TOKENS and len(w) > 1]
        toks[sp].extend(t)
        content[sp].extend(c)
        lengths[sp].append(len(t))

    stats_rows = []
    for sp in textlib.SPEAKERS:
        t = toks[sp]
        c = content[sp]
        l = lengths[sp]
        stats_rows.append(
            {
                "speaker": sp,
                "quote_count": len(l),
                "token_count": len(t),
                "content_token_count": len(c),
                "type_count": len(set(t)),
                "content_type_count": len(set(c)),
                "ttr": round(len(set(t)) / len(t), 4),
                "content_ttr": round(len(set(c)) / len(c), 4),
                "mean_len": round(statistics.mean(l), 2),
                "median_len": round(statistics.median(l), 2),
                "max_len": max(l),
            }
        )
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "speaker_basic_stats.csv",
        stats_rows,
        list(stats_rows[0]),
    )

    top_rows = []
    for sp in textlib.SPEAKERS:
        cnt = Counter(content[sp])
        total = sum(cnt.values())
        for rank, (word, n) in enumerate(cnt.most_common(30), start=1):
            top_rows.append(
                {
                    "speaker": sp,
                    "rank": rank,
                    "word": word,
                    "count": n,
                    "per_1000": round(n / total * 1000, 3),
                }
            )
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "top_content_words.csv",
        top_rows,
        ["speaker", "rank", "word", "count", "per_1000"],
    )

    all_words = Counter()
    for c in content.values():
        all_words.update(c)
    N = sum(all_words.values())

    g2_rows = []
    for sp in textlib.SPEAKERS:
        this = Counter(content[sp])
        n1 = sum(this.values())
        n2 = N - n1
        for word, total in all_words.items():
            if total < 3:
                continue
            a = this[word]
            b = n1 - a
            c = total - a
            d = n2 - c
            if a == 0 or a / n1 < c / n2:
                continue
            g2_rows.append(
                {
                    "speaker": sp,
                    "word": word,
                    "count_this": a,
                    "count_rest": c,
                    "per_1000_this": round(a / n1 * 1000, 3),
                    "per_1000_rest": round(c / n2 * 1000, 3),
                    "g2": round(g2(a, b, c, d), 3),
                }
            )
    g2_rows.sort(key=lambda r: (r["speaker"], -r["g2"]))
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "g2_keyness.csv",
        g2_rows,
        [
            "speaker",
            "word",
            "count_this",
            "count_rest",
            "per_1000_this",
            "per_1000_rest",
            "g2",
        ],
    )


def run_zeta():
    segs = textlib.make_segments(segment_size=SEGMENT_SIZE)

    cnt = Counter()
    for seg in segs:
        cnt.update(set(seg["tokens"]))
    vocab = [w for w, n in cnt.items() if n >= 2]

    rows = []
    for sp in textlib.SPEAKERS:
        my = [seg for seg in segs if seg["speaker"] == sp]
        rest = [seg for seg in segs if seg["speaker"] != sp]
        for word in vocab:
            p_my = sum(1 for seg in my if seg["tokens"].count(word) >= 2) / len(my)
            p_rest = sum(1 for seg in rest if seg["tokens"].count(word) >= 2) / len(
                rest
            )
            zeta = p_my + (1 - p_rest) - 1.0
            if zeta != 0.0:
                rows.append(
                    {
                        "speaker": sp,
                        "word": word,
                        "pres_A": round(p_my, 3),
                        "abs_rest": round(1 - p_rest, 3),
                        "zeta": round(zeta, 3),
                    }
                )
    rows.sort(key=lambda r: (r["speaker"], -r["zeta"]))
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "zeta_by_speaker.csv",
        rows,
        ["speaker", "word", "pres_A", "abs_rest", "zeta"],
    )


def run_significance():
    TOP_N = 10
    ALPHA = 0.05

    top_words = defaultdict(list)
    with (textlib.ANALYSIS_DIR / "zeta_by_speaker.csv").open() as f:
        for row in csv.DictReader(f):
            sp = row["speaker"]
            if float(row["zeta"]) > 0 and len(top_words[sp]) < TOP_N:
                top_words[sp].append(row["word"])

    toks_by_sp = textlib.speaker_token_lists()
    cnt_by_sp = {sp: Counter(t) for sp, t in toks_by_sp.items()}
    n_by_sp = {sp: len(t) for sp, t in toks_by_sp.items()}
    quotes = textlib.load_quotes()

    rows = []
    for sp in textlib.SPEAKERS:
        n1 = n_by_sp[sp]
        n2 = sum(v for s, v in n_by_sp.items() if s != sp)

        q1 = [textlib.tokenize(r["quote"]) for r in quotes if r["final_speaker"] == sp]
        q2 = [textlib.tokenize(r["quote"]) for r in quotes if r["final_speaker"] != sp]

        for word in top_words[sp]:
            a = cnt_by_sp[sp].get(word, 0)
            b = sum(cnt_by_sp[s].get(word, 0) for s in textlib.SPEAKERS if s != sp)

            p = (a + b) / (n1 + n2)
            se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
            u_prop = round((a / n1 - b / n2) / se, 4)
            p_prop = round(2 * (1 - stats.norm.cdf(abs(u_prop))), 6)

            r1 = [t.count(word) / len(t) * 1000 for t in q1 if t]
            r2 = [t.count(word) / len(t) * 1000 for t in q2 if t]
            u_mw, p_mw = stats.mannwhitneyu(r1, r2, alternative="two-sided")
            u_mw = round(u_mw, 2)
            p_mw = round(p_mw, 6)

            rows.append(
                {
                    "speaker": sp,
                    "word": word,
                    "count_this": a,
                    "n_this": n1,
                    "count_rest": b,
                    "n_rest": n2,
                    "per_1000_this": round(a / n1 * 1000, 3),
                    "per_1000_rest": round(b / n2 * 1000, 3),
                    "u_prop": u_prop,
                    "p_prop": p_prop,
                    "sig_prop": "*" if p_prop < ALPHA else "",
                    "u_mw": u_mw,
                    "p_mw": p_mw,
                    "sig_mw": "*" if p_mw < ALPHA else "",
                }
            )

    textlib.write_csv(
        textlib.ANALYSIS_DIR / "significance_tests.csv",
        rows,
        [
            "speaker",
            "word",
            "count_this",
            "n_this",
            "count_rest",
            "n_rest",
            "per_1000_this",
            "per_1000_rest",
            "u_prop",
            "p_prop",
            "sig_prop",
            "u_mw",
            "p_mw",
            "sig_mw",
        ],
    )


def run_delta():
    toks = textlib.speaker_token_lists()
    vocab = textlib.most_frequent_words(toks, 120)
    segs = textlib.make_segments(segment_size=SEGMENT_SIZE)

    freqs = [textlib.relative_frequencies(seg["tokens"], vocab) for seg in segs]

    means = {w: statistics.mean(f[w] for f in freqs) for w in vocab}
    stds = {w: statistics.pstdev(f[w] for f in freqs) or 1.0 for w in vocab}
    z = [{w: (f[w] - means[w]) / stds[w] for w in vocab} for f in freqs]

    def dist(a, b):
        return sum(abs(a[w] - b[w]) for w in vocab) / len(vocab)

    profiles = {}
    for sp in textlib.SPEAKERS:
        sp_z = [z[i] for i, seg in enumerate(segs) if seg["speaker"] == sp]
        profiles[sp] = {w: statistics.mean(v[w] for v in sp_z) for w in vocab}

    matrix = []
    for a in textlib.SPEAKERS:
        row = {"speaker": a}
        for b in textlib.SPEAKERS:
            row[b] = round(dist(profiles[a], profiles[b]), 4)
        matrix.append(row)
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "delta_speaker_distance_matrix.csv",
        matrix,
        ["speaker"] + textlib.SPEAKERS,
    )

    attr = []
    for i, seg in enumerate(segs):
        true_sp = seg["speaker"]
        dists = {}
        for sp in textlib.SPEAKERS:
            others = [z[j] for j, s in enumerate(segs) if s["speaker"] == sp and j != i]
            profile = {w: statistics.mean(v[w] for v in others) for w in vocab}
            dists[sp] = dist(z[i], profile)
        pred = min(dists, key=dists.get)
        row = {
            "segment_id": seg["segment_id"],
            "true_speaker": true_sp,
            "predicted": pred,
            "correct": "1" if pred == true_sp else "0",
        }
        for sp in textlib.SPEAKERS:
            row[f"delta_{sp}"] = round(dists[sp], 4)
        attr.append(row)
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "delta_segment_attribution.csv",
        attr,
        ["segment_id", "true_speaker", "predicted", "correct"]
        + [f"delta_{sp}" for sp in textlib.SPEAKERS],
    )


def run_naive_bayes():
    alpha = 1.0
    quotes = textlib.load_quotes()

    vocab = Counter()
    for row in quotes:
        vocab.update(textlib.tokenize(row["quote"]))
    V = len(vocab)

    def train(skip):
        counts = defaultdict(Counter)
        totals = defaultdict(int)
        nq = defaultdict(int)
        for i, row in enumerate(quotes):
            if i == skip:
                continue
            sp = row["final_speaker"]
            toks = textlib.tokenize(row["quote"])
            counts[sp].update(toks)
            totals[sp] += len(toks)
            nq[sp] += 1
        return counts, totals, nq

    def predict(toks, counts, totals, nq):
        total_q = sum(nq.values())
        best_sp = None
        best_score = float("-inf")
        for sp in textlib.SPEAKERS:
            score = math.log(nq[sp] / total_q)
            for t in toks:
                p = (counts[sp][t] + alpha) / (totals[sp] + alpha * V)
                score += math.log(p)
            if score > best_score:
                best_score = score
                best_sp = sp
        return best_sp

    conf = {sp: {sp2: 0 for sp2 in textlib.SPEAKERS} for sp in textlib.SPEAKERS}
    for i, row in enumerate(quotes):
        toks = textlib.tokenize(row["quote"])
        pred = predict(toks, *train(i))
        conf[row["final_speaker"]][pred] += 1

    summary = []
    for sp in textlib.SPEAKERS:
        tp = conf[sp][sp]
        fp = sum(conf[s][sp] for s in textlib.SPEAKERS if s != sp)
        fn = sum(conf[sp][s] for s in textlib.SPEAKERS if s != sp)
        pre = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * pre * rec / (pre + rec) if (pre + rec) > 0 else 0.0
        summary.append(
            {
                "speaker": sp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(pre, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    conf_rows = []
    for ts in textlib.SPEAKERS:
        row = {"true_speaker": ts}
        for ps in textlib.SPEAKERS:
            row[f"pred_{ps}"] = conf[ts][ps]
        conf_rows.append(row)

    textlib.write_csv(
        textlib.ANALYSIS_DIR / "naive_bayes_confusion.csv",
        conf_rows,
        ["true_speaker"] + [f"pred_{sp}" for sp in textlib.SPEAKERS],
    )
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "naive_bayes_summary.csv",
        summary,
        ["speaker", "tp", "fp", "fn", "precision", "recall", "f1"],
    )


def run_multivariate():
    toks = textlib.speaker_token_lists()
    segs = textlib.make_segments(segment_size=SEGMENT_SIZE)
    y = np.array([seg["speaker"] for seg in segs])

    def build_matrix(vocab):
        rows = []
        for seg in segs:
            cnt = Counter(seg["tokens"])
            n = len(seg["tokens"])
            rows.append([cnt.get(w, 0) / n for w in vocab])
        X = np.array(rows)
        stds = X.std(axis=0)
        stds[stds == 0] = 1.0
        return (X - X.mean(axis=0)) / stds

    vocab = textlib.most_frequent_words(toks, N_MFW_LDA)
    X = build_matrix(vocab)

    lda = LinearDiscriminantAnalysis()
    lda.fit(X, y)
    coords = lda.transform(X)

    fig, ax = plt.subplots(figsize=(9, 7))
    for sp in textlib.SPEAKERS:
        idx = [i for i, s in enumerate(y) if s == sp]
        xs = coords[idx, 0]
        ys = coords[idx, 1]
        ax.scatter(
            xs,
            ys,
            c=COLORS[sp],
            marker=MARKERS[sp],
            label=sp.capitalize(),
            s=70,
            edgecolors="white",
            linewidths=0.5,
            alpha=0.85,
        )
        ax.annotate(
            sp.capitalize(),
            xy=(xs.mean(), ys.mean()),
            fontsize=10,
            fontweight="bold",
            color=COLORS[sp],
            ha="center",
            va="bottom",
            xytext=(0, 8),
            textcoords="offset points",
        )
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel("ЛД1")
    ax.set_ylabel("ЛД2")
    ax.set_title("ЛДА-проекция сегментов речи (10 наиб. частых слов)", fontsize=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(textlib.ANALYSIS_DIR / "lda_scatter.png", dpi=150)
    plt.close(fig)

    ev = lda.explained_variance_ratio_
    var_rows = []
    for i, v in enumerate(ev):
        var_rows.append(
            {
                "ld": f"LD{i+1}",
                "variance": round(v, 4),
                "cumulative": round(sum(ev[: i + 1]), 4),
            }
        )
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "lda_explained_variance.csv",
        var_rows,
        ["ld", "variance", "cumulative"],
    )

    coord_rows = []
    for i, seg in enumerate(segs):
        row = {"segment_id": seg["segment_id"], "speaker": seg["speaker"]}
        for j in range(coords.shape[1]):
            row[f"LD{j+1}"] = round(coords[i, j], 4)
        coord_rows.append(row)
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "lda_coordinates.csv",
        coord_rows,
        ["segment_id", "speaker"] + [f"LD{j+1}" for j in range(coords.shape[1])],
    )


def run_collocations():
    TOP_WORDS = 20
    quotes = textlib.load_quotes()

    rows = []
    for sp in textlib.SPEAKERS:
        sp_quotes = [
            textlib.tokenize(r["quote"]) for r in quotes if r["final_speaker"] == sp
        ]

        cnt = Counter()
        for toks in sp_quotes:
            cnt.update(
                t
                for t in toks
                if t not in STOPWORDS and t not in NAME_TOKENS and len(t) > 1
            )
        vocab = [w for w, _ in cnt.most_common(TOP_WORDS)]

        for i in range(len(vocab)):
            for j in range(i + 1, len(vocab)):
                w1 = vocab[i]
                w2 = vocab[j]
                a = sum(1 for toks in sp_quotes if w1 in toks and w2 in toks)
                b = sum(1 for toks in sp_quotes if w1 in toks and w2 not in toks)
                c = sum(1 for toks in sp_quotes if w1 not in toks and w2 in toks)
                if a == 0:
                    continue
                dice = round(2 * a / (2 * a + b + c), 4)
                jaccard = round(a / (a + b + c), 4)
                rows.append(
                    {
                        "speaker": sp,
                        "word1": w1,
                        "word2": w2,
                        "a": a,
                        "b": b,
                        "c": c,
                        "dice": dice,
                        "jaccard": jaccard,
                    }
                )

    rows.sort(key=lambda r: (r["speaker"], -r["dice"]))
    textlib.write_csv(
        textlib.ANALYSIS_DIR / "collocations.csv",
        rows,
        ["speaker", "word1", "word2", "a", "b", "c", "dice", "jaccard"],
    )


if __name__ == "__main__":
    textlib.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    run_primary()
    run_zeta()
    run_significance()
    run_delta()
    run_naive_bayes()
    run_multivariate()
    run_collocations()
