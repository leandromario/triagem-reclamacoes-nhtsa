"""Métricas compartilhadas pela validação, piloto e avaliação final."""

from collections import Counter
from math import ceil
from statistics import median

from sklearn.metrics import precision_recall_fscore_support

INVALID = "INVÁLIDA"


def classification(cases: list[dict], predictions: list[dict], labels: list[str]) -> dict:
    expected = {record["id"]: record["categoria"] for record in cases}
    received = {record["id"]: record for record in predictions}
    if len(expected) != len(cases) or len(received) != len(predictions):
        raise ValueError("IDs repetidos na referência ou nas previsões.")
    if not expected or expected.keys() != received.keys():
        raise ValueError("Os IDs previstos divergem da referência.")
    actual = list(expected.values())
    predicted = [received[case_id]["previsao"] for case_id in expected]
    if set(actual) - set(labels) or set(predicted) - {*labels, None}:
        raise ValueError("Categoria fora do conjunto congelado.")
    normalized = [label if label is not None else INVALID for label in predicted]
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, normalized, labels=labels, zero_division=0,
    )
    per_class = {
        label: {"precisao": float(p), "revocacao": float(r), "f1": float(f), "suporte": int(n)}
        for label, p, r, f, n in zip(labels, precision, recall, f1, support, strict=True)
    }
    supported = [item["f1"] for item in per_class.values() if item["suporte"]]
    frequencies = Counter(zip(actual, normalized, strict=True))
    valid = sum(label is not None for label in predicted)
    return {
        "f1_macro": sum(supported) / len(supported),
        "casos": len(cases),
        "validas": valid,
        "cobertura": valid / len(cases),
        "por_categoria": per_class,
        "sem_suporte": [label for label in labels if not per_class[label]["suporte"]],
        "confusao": {
            label: {target: frequencies[label, target] for target in [*labels, INVALID]}
            for label in labels
        },
    }


def operations(records: list[dict]) -> dict:
    elapsed = sorted(row["latencia_s"] for row in records)
    input_tokens = [row["tokens_entrada"] for row in records if row["tokens_entrada"] is not None]
    output_tokens = [row["tokens_saida"] for row in records if row["tokens_saida"] is not None]
    return {
        "inferencia_s": sum(elapsed),
        "mediana_s": median(elapsed),
        "p90_s": elapsed[ceil(0.90 * len(elapsed)) - 1],
        "tokens_entrada": sum(input_tokens),
        "tokens_saida": sum(output_tokens),
        "casos_com_tokens_entrada": len(input_tokens),
        "casos_com_tokens_saida": len(output_tokens),
        "falhas": dict(sorted(Counter(row["falha"] for row in records if row["falha"]).items())),
    }
