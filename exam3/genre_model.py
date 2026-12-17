import re
from functools import lru_cache

from pymorphy3 import MorphAnalyzer

# Ищем все русские слова
WORD_PATTERN = re.compile(r"[а-яё]+(?:[-‐‑][а-яё]+)*", re.IGNORECASE)
# Смотрим есть ли дореформенные буквы
OLD_LETTERS = re.compile(r"[ѣіѳѵ]", re.IGNORECASE)
# Если есть, то заменяем их на современные, убирая твёрдый знак в конце слова
LETTER_MAP = str.maketrans("ѣіѳѵѢІѲѴ‐‑", "еифиЕИФИ--")
# В случае твёрдого знака в конце слова, который не является частью слова, удаляем его
FINAL_HARD_SIGN = re.compile(r"(?<=[а-яё])ъ(?![а-яё])", re.IGNORECASE)

# Размер окна для анализа и обучения текста
WINDOW_SIZE = 900

# Минимальное количество слов в тексте для анализа
MIN_WORDS = 60


def russian_words(text):
    """Возвращаем список русских слов в тексте, приводя их к одной форме"""
    if OLD_LETTERS.search(text):
        text = FINAL_HARD_SIGN.sub("", text.translate(LETTER_MAP))
    return WORD_PATTERN.findall(text)


def windows(words):
    """Разбиваем последовательность слов на окна размера WINDOW_SIZE"""
    if len(words) <= WINDOW_SIZE:
        return [words]
    last = len(words) - WINDOW_SIZE
    if len(words) < 2 * WINDOW_SIZE:
        return [words[last // 2:last // 2 + WINDOW_SIZE]]
    starts = [0, last] if len(words) < 3 * \
        WINDOW_SIZE else [0, last // 2, last]
    return [words[start:start + WINDOW_SIZE] for start in starts]


@lru_cache(maxsize=1)
def analyzer():
    """Создаём объкет MorphAnalyzer и кэшируем его"""
    return MorphAnalyzer()


@lru_cache(maxsize=120000)
def parse_word(word):
    """Возвращаем лемму и часть речи слова и кэшируем результат"""
    parse = analyzer().parse(word)[0]
    return parse.normal_form, str(parse.tag.POS or "")


def lemma_documents(word_windows):
    """Возвращаем словарь с двумя списками документов - все леммы и только сущ-ные"""
    documents = {"all": [], "nouns": []}
    for words in word_windows:
        parsed = [parse_word(word.lower().translate(LETTER_MAP))
                  for word in words]
        documents["all"].append(" ".join(lemma for lemma, _ in parsed))
        documents["nouns"].append(
            " ".join(lemma for lemma, pos in parsed if pos == "NOUN"))
    return documents


def predict_text(bundle, text):
    """Возвращаем словарь с результатами анализа текста"""
    words = russian_words(text)
    if len(words) < MIN_WORDS:
        raise ValueError(
            f"Добавьте хотя бы {MIN_WORDS} русских слов для анализа.")

    word_windows = windows(words)
    documents = lemma_documents(word_windows)[bundle["variant"]]
    model = bundle["model"]
    scores = model.predict_proba(documents).mean(axis=0)
    top_indices = scores.argsort()[::-1][:3]
    best, second = top_indices[:2]
    vectorizer = model.named_steps["countvectorizer"]
    classifier = model.named_steps["logisticregression"]
    transformed = model[:-1].transform(documents)
    weights = classifier.coef_[best] - classifier.coef_.mean(axis=0)
    contributions = transformed.mean(axis=0).A1 * weights
    indices = sorted(contributions.nonzero()[
                     0], key=lambda index: -contributions[index])
    terms = vectorizer.get_feature_names_out()
    explanation = [terms[index]
                   for index in indices[:8] if contributions[index] > 0]

    return {
        "genres": [{"name": str(model.classes_[index]),
        "score": float(scores[index])} for index in top_indices],
        "words": len(words),
        "analyzed_words": sum(map(len, word_windows)),
        "low_confidence": bool(scores[best] < 0.35 or scores[best] - scores[second] < 0.12), # Говорим насколько модель уверена в своём выборе
        "terms": explanation,
        "analyzer": "Существительные" if bundle["variant"] == "nouns" else "Все леммы",
    }
