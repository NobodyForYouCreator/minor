import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from genre_model import lemma_documents, russian_words, windows

ROOT = Path(__file__).resolve().parent
VARIANT_LABELS = {"all": "Все леммы", "nouns": "Леммы существительных"}


def load_corpus():
    """Загружаем корпус из corpus.csv"""
    with (ROOT / "corpus.csv").open(encoding="utf-8", newline="") as file:
        corpus = list(csv.DictReader(file))
    if len({work["work_id"] for work in corpus}) != len(corpus):
        raise ValueError("В корпусе повторяются work_id.")
    for work in corpus:
        path = ROOT / "texts" / f"{work['work_id']}.txt"
        work["documents"] = lemma_documents(
            windows(russian_words(path.read_text(encoding="utf-8"))))
    return corpus


def grouped_folds(corpus, n_splits, seed):
    """Возвращаем разбиения корпуса на обучающие и проверочные индексы с учётом авторов,
    чтобы один автор не попадал в обучающую и проверочную выборку одновременно"""
    labels = [work["genre"] for work in corpus]
    authors = [work["author"] for work in corpus]
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(corpus, labels, groups=authors))


def indices(corpus):
    """Возвращаем индексы обучающей и проверочной выборки с учётом авторов"""
    targets = {genre: count / 5 for genre,
               count in Counter(work["genre"] for work in corpus).items()}
    options = []
    for seed in range(20):
        for train, test in grouped_folds(corpus, 5, seed):
            counts = Counter(corpus[i]["genre"] for i in test)
            if set(counts) != set(targets):
                continue
            imbalance = sum(abs(counts[genre] - size)
                            for genre, size in targets.items())
            options.append((imbalance, train, test))
    if not options:
        raise ValueError(
            "Невозможно выделить авторскую проверочную выборку со всеми жанрами.")
    _, train, test = min(options, key=lambda option: option[0])
    return train, test


def new_model():
    """Создаём модель на базе CountVectorizer и LogisticRegression"""
    return make_pipeline(
        CountVectorizer(analyzer=str.split, binary=True, min_df=2),
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=1000),
    )


def fit_model(corpus, indices, variant):
    """Обучаем модель на корпусе по указанным индексам и выбранному варианту"""
    documents, labels, weights = [], [], []
    for i in indices:
        work = corpus[i]
        fragments = work["documents"][variant]
        documents.extend(fragments)
        labels.extend([work["genre"]] * len(fragments))
        weights.extend([1 / len(fragments)] * len(fragments))
    model = new_model()
    model.fit(documents, labels, logisticregression__sample_weight=weights)
    return model


def evaluate(model, corpus, indices, variant):
    """Возвращаем словарь с метриками качества модели на корпусе по указанным индексам и выбранному варианту"""
    labels, predictions, correct_in_top3 = [], [], []
    for i in indices:
        work = corpus[i]
        scores = model.predict_proba(work["documents"][variant]).mean(axis=0)
        ranking = model.classes_[np.argsort(scores)[::-1]]
        labels.append(work["genre"])
        predictions.append(str(ranking[0]))
        correct_in_top3.append(work["genre"] in ranking[:3])
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=model.classes_, average="macro", zero_division=0)),
        "top3": mean(map(int, correct_in_top3)),
        "confusion": confusion_matrix(labels, predictions, labels=model.classes_).tolist(),
        "predictions": predictions,
    }


def main():
    """Обучаем модель на корпусе и сохраняем её вместе с отчётом о качестве

    Сохранили модель в expanded/model.joblib, чтобы использовать её в дальнейшем на сайте

    И отчёт о качестве в evaluation.json, чтобы можно было посмотреть, как модель работает на корпусе
    """
    corpus = load_corpus()
    train, test = indices(corpus)
    development = [corpus[i] for i in train]
    folds = [
        (fit, check)
        for fit, check in grouped_folds(development, 4, 42)
        if len({development[i]["genre"] for i in fit}) == 10
    ]
    if len(folds) != 4:
        raise ValueError("В одном из обучающих разбиений отсутствует жанр.")
    assert {corpus[i]["author"]
            for i in train}.isdisjoint(corpus[i]["author"] for i in test)

    results = {}
    with threadpool_limits(limits=1):
        for variant in VARIANT_LABELS:
            development_scores = []
            for fit, check in folds:
                model = fit_model(development, fit, variant)
                development_scores.append(
                    evaluate(model, development, check, variant)["macro_f1"])
            results[variant] = {
                "development_macro_f1": mean(development_scores)}

        selected = max(
            results, key=lambda name: results[name]["development_macro_f1"])
        for variant in VARIANT_LABELS:
            model = fit_model(corpus, train, variant)
            results[variant].update(evaluate(model, corpus, test, variant))

        app_model = fit_model(corpus, range(len(corpus)), selected)

    report = {
        "texts": len(corpus),
        "authors": len({work["author"] for work in corpus}),
        "train_texts": len(train),
        "test_texts": len(test),
        "selected": selected,
        "genres": sorted({work["genre"] for work in corpus}),
        "counts": dict(sorted(Counter(work["genre"] for work in corpus).items())),
        "test_counts": dict(sorted(Counter(corpus[i]["genre"] for i in test).items())),
        "train_ids": [corpus[i]["work_id"] for i in train],
        "test_ids": [corpus[i]["work_id"] for i in test],
        "variants": results,
    }

    (ROOT / "evaluation.json").write_text(json.dumps(report,
                                                     ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    bundle = {"model": app_model, "variant": selected, "stats": report}
    joblib.dump(bundle, ROOT / "expanded" / "model.joblib", compress=3)
    print(
        f"Произведений: {len(corpus)}. Обучение: {len(train)}. Проверка: {len(test)}.")
    for variant, metrics in results.items():
        print(
            f"{VARIANT_LABELS[variant]}: macro-F1 {metrics['macro_f1']:.3f}, top-3 {metrics['top3']:.1%}")
    print(f"Модель для сайта: {VARIANT_LABELS[selected]}")


if __name__ == "__main__":
    main()
