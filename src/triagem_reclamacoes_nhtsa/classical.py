"""Ajuste e seleção dos baselines clássicos."""

from time import perf_counter

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .metrics import classification
from .protocol import SEED, TRAIN, VALIDATION, public_cases, select_period
from .storage import digest, write_json

BASELINE = "majoritaria"
TFIDF = "tfidf"
LLM = "llm"
METHODS = (BASELINE, TFIDF, LLM)
VECTORIZER_OPTIONS = {"ngram_range": (1, 2), "min_df": 2, "max_features": 80_000, "sublinear_tf": True}
REGRESSION_OPTIONS = {"solver": "lbfgs", "max_iter": 500, "random_state": SEED}


def fit_predict(method: str, weights: str | None, train: list[dict], target: list[dict]) -> tuple:
    x_train = [row["descricao"] for row in train]
    y_train = [row["categoria"] for row in train]
    x_target = [row["descricao"] for row in target]
    if method == BASELINE:
        estimator = DummyClassifier(strategy="most_frequent")
    elif method == TFIDF:
        estimator = Pipeline([
            ("tfidf", TfidfVectorizer(**VECTORIZER_OPTIONS)),
            ("regressao", LogisticRegression(class_weight=weights, **REGRESSION_OPTIONS)),
        ])
    else:
        raise ValueError("Método clássico desconhecido.")

    with threadpool_limits(limits=1):
        started = perf_counter()
        estimator.fit(x_train, y_train)
        fit_time = perf_counter() - started
        started = perf_counter()
        labels = estimator.predict(x_target)
        inference_time = perf_counter() - started
    predictions = [
        {"id": row["id"], "previsao": str(label)} for row, label in zip(target, labels, strict=True)
    ]
    timing = {"ajuste_s": fit_time, "inferencia_s": inference_time}
    if method == BASELINE:
        timing["classe_majoritaria"] = str(estimator.classes_[estimator.class_prior_.argmax()])
    return predictions, timing


def validate_classical(folder, records, summary):
    train = select_period(records, TRAIN)
    validation = select_period(records, VALIDATION)
    scores = {}
    for name, method, weights in [
        (BASELINE, BASELINE, None), ("tfidf_sem_pesos", TFIDF, None),
        ("tfidf_balanceado", TFIDF, "balanced"),
    ]:
        predictions, timing = fit_predict(method, weights, train, validation)
        scores[name] = {
            **classification(public_cases(validation), predictions, summary["categorias"]),
            **timing,
        }
    weighted_is_better = scores["tfidf_balanceado"]["f1_macro"] > scores["tfidf_sem_pesos"]["f1_macro"]
    result = {
        **summary,
        "preparados_sha256": digest(folder / "preparados.json"),
        "casos_treino": len(train),
        "casos_validacao": len(validation),
        "vetorizador": VECTORIZER_OPTIONS,
        "regressao": REGRESSION_OPTIONS,
        "peso_escolhido": "balanced" if weighted_is_better else None,
        "validacao_2023": scores,
    }
    write_json(folder / "classicos.json", result)
    return result
