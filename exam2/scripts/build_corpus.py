import argparse
import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_TEXT = ROOT / "raw_text.txt"
BOOKNLP_DIR = ROOT / "booknlp_output"
MODEL_DIR = ROOT / "booknlp_models"
EXTRACTED_DIR = ROOT / "extracted"
CORPUS_DIR = ROOT / "corpus"
VOYANT_DIR = CORPUS_DIR / "voyant_by_speaker"

BOOKNLP_QUOTES = BOOKNLP_DIR / "billy_milligan.quotes"
BOOKNLP_ENTITIES = BOOKNLP_DIR / "billy_milligan.entities"
QUOTES_FOR_REVIEW = EXTRACTED_DIR / "quotes_for_review.csv"
QUOTES = EXTRACTED_DIR / "quotes.csv"

TARGET_SPEAKERS = ["billy", "arthur", "ragen", "allen", "tommy"]

TARGET_ALIASES = {
    "billy": {"billy", "bill", "william", "milligan"},
    "arthur": {"arthur"},
    "ragen": {"ragen"},
    "allen": {"allen"},
    "tommy": {"tommy"},
    "danny": {"danny"},
    "david": {"david"},
    "adalana": {"adalana"},
    "kevin": {"kevin"},
    "philip": {"philip", "phillip"},
}

AMBIGUOUS_WORDS = {
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "i",
    "me",
    "my",
    "you",
    "we",
    "they",
    "them",
    "someone",
}


def _words(text: str) -> set[str]:
    return set("".join(ch.lower() if ch.isalpha() else " " for ch in text).split())


def _speaker_from_mention(mention: str) -> str:
    w = _words(mention)
    matches = [sp for sp, aliases in TARGET_ALIASES.items() if w & aliases]
    return matches[0] if len(matches) == 1 else ""


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def step_run_booknlp() -> None:
    try:
        from booknlp.booknlp import BookNLP
    except ImportError:
        raise SystemExit("BookNLP is not installed. Run: pip install booknlp")
    BOOKNLP_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_params = {
        "pipeline": "entity,quote",
        "model": "small",
        "model_path": str(MODEL_DIR),
        "spacy_model": "en_core_web_sm",
    }
    BookNLP("en", model_params).process(
        str(RAW_TEXT), str(BOOKNLP_DIR), "billy_milligan"
    )
    print(f"BookNLP finished → {BOOKNLP_QUOTES}")


def step_prepare_quotes() -> None:
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    rows = []
    with BOOKNLP_QUOTES.open("r", encoding="utf-8", newline="") as f:
        for qid, row in enumerate(csv.DictReader(f, delimiter="\t"), start=1):
            mention = row["mention_phrase"]
            guess = _speaker_from_mention(mention)
            counts[guess or mention] += 1
            rows.append(
                {
                    "quote_id": f"q{qid:04d}",
                    "quote_start": row["quote_start"],
                    "quote_end": row["quote_end"],
                    "mention_phrase": mention,
                    "char_id": row["char_id"],
                    "speaker_guess": guess,
                    "final_speaker": "",
                    "keep": "1" if guess else "0",
                    "quote": row["quote"],
                }
            )
    _write_csv(
        QUOTES_FOR_REVIEW,
        rows,
        [
            "quote_id",
            "quote_start",
            "quote_end",
            "mention_phrase",
            "char_id",
            "speaker_guess",
            "final_speaker",
            "keep",
            "quote",
        ],
    )
    _write_csv(
        EXTRACTED_DIR / "quote_speaker_guess_counts.csv",
        [{"speaker_or_mention": k, "quote_count": v} for k, v in counts.most_common()],
        ["speaker_or_mention", "quote_count"],
    )
    print(f"{len(rows)} quotes → {QUOTES_FOR_REVIEW}")


def _build_cluster_map() -> dict:
    cluster_mentions: dict = defaultdict(Counter)
    with BOOKNLP_ENTITIES.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cluster_mentions[row["COREF"]][row["text"]] += 1
    result = {}
    for char_id, mentions in cluster_mentions.items():
        target_counts: Counter = Counter()
        for mention, count in mentions.items():
            w = _words(mention)
            if w <= AMBIGUOUS_WORDS:
                continue
            for sp, aliases in TARGET_ALIASES.items():
                if w & aliases:
                    target_counts[sp] += count
        if not target_counts:
            continue
        sp, sp_cnt = target_counts.most_common(1)[0]
        total = sum(target_counts.values())
        purity = sp_cnt / total
        if total >= 20 and purity >= 0.95 and len(target_counts) == 1:
            result[char_id] = (sp, purity, "high_purity_char_cluster")
    return result


def step_auto_check() -> None:
    cluster_map = _build_cluster_map()
    rows = []
    with QUOTES_FOR_REVIEW.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            auto_sp = _speaker_from_mention(row["mention_phrase"])
            confidence = ""
            reason = ""
            if auto_sp:
                confidence = "high"
                reason = "explicit_target_name_in_mention"
            elif row["char_id"] in cluster_map:
                auto_sp, purity, reason = cluster_map[row["char_id"]]
                confidence = f"medium:{purity:.2f}"
            if confidence == "high":
                row["final_speaker"] = auto_sp
            row.update(
                {
                    "auto_speaker": auto_sp,
                    "confidence": confidence,
                    "needs_review": "0" if confidence == "high" else "1",
                    "decision_reason": reason or "unresolved",
                    "quote_word_count": str(
                        len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", row["quote"]))
                    ),
                }
            )
            rows.append(row)
    out_fields = fieldnames + [
        "auto_speaker",
        "confidence",
        "needs_review",
        "decision_reason",
        "quote_word_count",
    ]
    _write_csv(QUOTES, rows, out_fields)
    high = sum(
        1
        for r in rows
        if r["confidence"] == "high" and r["final_speaker"] in TARGET_SPEAKERS
    )
    print(f"{len(rows)} rows total, {high} high-confidence named → {QUOTES}")


def step_build_corpus() -> None:
    VOYANT_DIR.mkdir(parents=True, exist_ok=True)
    fragments_root = CORPUS_DIR / "fragments"
    for sp in TARGET_SPEAKERS:
        (fragments_root / sp).mkdir(parents=True, exist_ok=True)
    for p in VOYANT_DIR.glob("*.txt"):
        p.unlink()

    rows_by_sp: dict = defaultdict(list)
    with QUOTES.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sp = row["final_speaker"]
            if sp not in TARGET_SPEAKERS:
                continue
            quote = " ".join(row["quote"].replace("\t", " ").split())
            if not quote:
                continue
            rows_by_sp[sp].append((row, quote))

    metadata = []
    for sp in TARGET_SPEAKERS:
        for idx, (row, quote) in enumerate(rows_by_sp[sp], start=1):
            frag_id = f"{sp}_{idx:04d}"
            fpath = fragments_root / sp / f"{frag_id}.txt"
            fpath.write_text(quote + "\n", encoding="utf-8")
            metadata.append(
                {
                    "fragment_id": frag_id,
                    "speaker": sp,
                    "quote_id": row["quote_id"],
                    "quote_start": row["quote_start"],
                    "quote_end": row["quote_end"],
                    "word_count": row.get("quote_word_count", ""),
                    "source_file": str(fpath.relative_to(ROOT)),
                }
            )
        (VOYANT_DIR / f"{sp}.txt").write_text(
            "\n\n".join(q for _, q in rows_by_sp[sp]) + "\n", encoding="utf-8"
        )

    _write_csv(
        CORPUS_DIR / "metadata.csv",
        metadata,
        [
            "fragment_id",
            "speaker",
            "quote_id",
            "quote_start",
            "quote_end",
            "word_count",
            "source_file",
        ],
    )

    stats = []
    for sp in TARGET_SPEAKERS:
        wcs = [
            int(r["quote_word_count"])
            for r, _ in rows_by_sp.get(sp, [])
            if r.get("quote_word_count")
        ]
        if wcs:
            stats.append(
                {
                    "speaker": sp,
                    "quote_count": len(wcs),
                    "total_words": sum(wcs),
                    "mean_words": f"{statistics.mean(wcs):.2f}",
                    "median_words": f"{statistics.median(wcs):.2f}",
                    "min_words": min(wcs),
                    "max_words": max(wcs),
                }
            )
    _write_csv(
        EXTRACTED_DIR / "quotes_stats.csv",
        stats,
        [
            "speaker",
            "quote_count",
            "total_words",
            "mean_words",
            "median_words",
            "min_words",
            "max_words",
        ],
    )

    print(f"{len(metadata)} fragments → {fragments_root}/")
    print(f"Voyant files → {VOYANT_DIR}/")
    print(f"Stats → {EXTRACTED_DIR}/quotes_stats.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="1=BookNLP  2=prepare  3=auto-check  4=build-corpus (default)",
    )
    args = parser.parse_args()

    if args.step == 1:
        step_run_booknlp()
    elif args.step == 2:
        step_prepare_quotes()
    elif args.step == 3:
        step_auto_check()
    else:
        step_build_corpus()
        print("\n✓ Done. Corpus rebuilt from extracted/quotes.csv")
