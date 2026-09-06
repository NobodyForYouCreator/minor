import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUOTES = ROOT / "extracted" / "quotes.csv"
ANALYSIS_DIR = ROOT / "analysis"

SPEAKERS = ["allen", "arthur", "billy", "ragen", "tommy"]

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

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


def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    return TOKEN_RE.findall(normalized)


def load_quotes() -> list[dict]:
    with QUOTES.open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def speaker_token_lists(drop_names: bool = False) -> dict[str, list[str]]:
    tokens: dict[str, list[str]] = defaultdict(list)
    for row in load_quotes():
        toks = tokenize(row["quote"])
        if drop_names:
            toks = [t for t in toks if t not in NAME_TOKENS]
        tokens[row["final_speaker"]].extend(toks)
    return tokens


def make_segments(
    segment_size: int = 200,
    keep_remainder_min: int = 100,
    drop_names: bool = False,
) -> list[dict]:
    segments: list[dict] = []
    for speaker in SPEAKERS:
        stream = speaker_token_lists(drop_names=drop_names)[speaker]
        index = 0
        position = 0
        while position < len(stream):
            chunk = stream[position : position + segment_size]
            if len(chunk) < segment_size and len(chunk) < keep_remainder_min:
                break
            segments.append(
                {
                    "segment_id": f"{speaker}_{index:02d}",
                    "speaker": speaker,
                    "tokens": chunk,
                }
            )
            index += 1
            position += segment_size
    return segments


def most_frequent_words(token_lists: dict[str, list[str]], top_n: int) -> list[str]:
    overall = Counter()
    for tokens in token_lists.values():
        overall.update(tokens)
    return [word for word, _ in overall.most_common(top_n)]


def relative_frequencies(tokens: list[str], vocabulary: list[str]) -> dict[str, float]:
    counts = Counter(tokens)
    total = len(tokens)
    if total == 0:
        return {word: 0.0 for word in vocabulary}
    return {word: counts.get(word, 0) / total for word in vocabulary}


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
