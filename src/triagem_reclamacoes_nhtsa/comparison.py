"""Incerteza da diferença entre os dois classificadores de texto."""

import numpy as np

from .classical import LLM, TFIDF
from .protocol import SEED

RESAMPLES = 10_000
CONFIDENCE = 0.95


def f1_by_label(confusion: np.ndarray) -> np.ndarray:
    """F1 por categoria. Eixos finais: categoria registrada e prevista, com inválidas na última coluna."""
    size = confusion.shape[-2]
    hits = np.diagonal(confusion[..., :size], axis1=-2, axis2=-1)
    total = confusion.sum(axis=-1) + confusion[..., :size].sum(axis=-2)
    return np.divide(2 * hits, total, out=np.zeros(hits.shape), where=total > 0)


def interval(values: np.ndarray) -> list[float]:
    tail = 100 * (1 - CONFIDENCE) / 2
    return [float(value) for value in np.percentile(values, [tail, 100 - tail])]


def paired_comparison(cases: list[dict], methods: dict, labels: list[str], resamples: int = RESAMPLES) -> dict:
    """Bootstrap pareado: cada reamostra sorteia os mesmos relatos para os dois métodos.

    O sorteio ocorre dentro de cada categoria registrada, como na seleção do teste.
    """
    size = len(labels)
    codes = {label: index for index, label in enumerate([*labels, None])}
    actual = np.array([codes[case["categoria"]] for case in cases])
    predicted = {}
    for method in (TFIDF, LLM):
        received = {row["id"]: codes[row["previsao"]] for row in methods[method]["previsoes"]}
        predicted[method] = np.array([received[case["id"]] for case in cases])

    rng = np.random.default_rng(SEED)
    confusion = {method: np.zeros((resamples, size, size + 1), dtype=np.int64) for method in predicted}
    observed = {method: np.zeros((size, size + 1), dtype=np.int64) for method in predicted}
    supported = []
    for label in range(size):
        rows = np.flatnonzero(actual == label)
        if not len(rows):
            continue
        supported.append(label)
        for method, values in predicted.items():
            observed[method][label] = np.bincount(values[rows], minlength=size + 1)
        for index in range(resamples):
            drawn = rows[rng.integers(0, len(rows), len(rows))]
            for method, values in predicted.items():
                confusion[method][index, label] = np.bincount(values[drawn], minlength=size + 1)

    point = {method: f1_by_label(table)[supported] for method, table in observed.items()}
    scores = {method: f1_by_label(table)[:, supported] for method, table in confusion.items()}
    gap = scores[TFIDF] - scores[LLM]
    correct = {method: values == actual for method, values in predicted.items()}
    return {
        "diferenca": f"{TFIDF} - {LLM}",
        "metodo": "bootstrap percentil pareado e estratificado por categoria",
        "reamostras": resamples, "confianca": CONFIDENCE, "semente": SEED, "casos": len(cases),
        "f1_macro": {
            **{method: {"valor": float(point[method].mean()), "intervalo": interval(scores[method].mean(axis=1))}
               for method in (TFIDF, LLM)},
            "diferenca": {"valor": float(point[TFIDF].mean() - point[LLM].mean()),
                          "intervalo": interval(gap.mean(axis=1))},
        },
        "f1_por_categoria": {
            labels[label]: {"diferenca": float(point[TFIDF][index] - point[LLM][index]),
                            "intervalo": interval(gap[:, index])}
            for index, label in enumerate(supported)
        },
        "acertos": {
            "ambos": int((correct[TFIDF] & correct[LLM]).sum()),
            "somente_tfidf": int((correct[TFIDF] & ~correct[LLM]).sum()),
            "somente_llm": int((~correct[TFIDF] & correct[LLM]).sum()),
            "nenhum": int((~correct[TFIDF] & ~correct[LLM]).sum()),
        },
    }
