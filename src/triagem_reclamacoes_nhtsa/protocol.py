"""Preparação temporal de textos e amostragem estratificada."""

import hmac
import os
import random
import re
import secrets
from collections import Counter, defaultdict
from pathlib import Path

from .audit import category_candidates, count_table
from .storage import digest, read_json, write_json

SEED = 42
TRAIN, VALIDATION, TEST = "treino", "validacao", "teste"
MASKS = (
    (re.compile(r"https?://[^\s<>]+|www\.[^\s<>]+", re.I), "url"),
    (re.compile(r"\b[\w.+%-]+@[\w.-]+\.[a-z]{2,}\b", re.I), "email"),
    (re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b", re.I), "vin"),
    (re.compile(r"\bVIN\s*[:#=]?\s*\[?(?=[A-Z0-9*]{5,}\b)(?=[A-Z0-9*]*\d)[A-Z0-9*]{5,}\]?", re.I), "vin"),
    (re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)"), "telefone"),
    (re.compile(r"\b(?:ODI(?:\s*(?:NO|NUMBER))?|NHTSA|CASE|COMPLAINT|CLAIM)\s*(?:NO\.?|NUMBER|ID|#|:)\s*\d{5,}\b", re.I), "referencia"),
)


def mask(text: str) -> str:
    for pattern, name in MASKS:
        text = pattern.sub(f"[{name}]", text)
    return text


def period(day: str) -> str:
    year = int(day[:4])
    return TRAIN if year <= 2022 else VALIDATION if year == 2023 else TEST


def private_key(folder: Path) -> bytes:
    path = folder / "chave-ids"
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return path.read_bytes()
    key = secrets.token_bytes(32)
    with os.fdopen(handle, "wb") as output:
        output.write(key)
    return key


def opaque(key: bytes, odi: str) -> str:
    return hmac.digest(key, odi.encode(), "sha256").hex()[:32]


def remove_cross_period_duplicates(eligible: list[dict]) -> tuple[list[dict], Counter]:
    earliest = {}
    retained = []
    excluded = Counter()
    for row in sorted(eligible, key=lambda item: (item["data"], item["odino"])):
        text = mask(row["descricao"])
        split = period(row["data"])
        text_key = text.casefold()
        if earliest.setdefault(text_key, split) != split:
            excluded[row["data"][:4], row["categoria"]] += 1
            continue
        retained.append({**row, "descricao": text, "periodo": split})
    return retained, excluded


def assert_disjoint(records: list[dict]) -> None:
    seen_ids = set()
    seen_text = {}
    for row in records:
        if row["odino"] in seen_ids:
            raise ValueError("ODINO repetido na base preparada.")
        seen_ids.add(row["odino"])
        text = row["descricao"].casefold()
        if seen_text.setdefault(text, row["periodo"]) != row["periodo"]:
            raise ValueError("Descrição compartilhada entre períodos.")


def prepare(folder: Path, source: dict) -> tuple[list[dict], dict]:
    audit = read_json(folder / "auditoria.json")
    if audit["fonte_sha256"] != source["sha256"]:
        raise ValueError("A auditoria diverge da fonte ativa.")
    eligible = read_json(folder / "elegiveis.json")
    retained, excluded = remove_cross_period_duplicates(eligible)
    counts = count_table(Counter((row["data"][:4], row["categoria"]) for row in retained))
    candidates = category_candidates(counts)
    labels = [item["categoria"] for item in candidates if item["selecionada"]]
    summary = {
        "fonte_sha256": source["sha256"],
        "elegiveis_sha256": digest(folder / "elegiveis.json"),
        "exclusoes_duplicatas_entre_periodos": count_table(excluded),
        "total_duplicatas_entre_periodos": excluded.total(),
        "categorias": labels,
        "candidatas": candidates,
        "suporte": {
            split: {label: sum(counts.get(year, {}).get(label, 0) for year in years) for label in labels}
            for split, years in [(TRAIN, ("2020", "2021", "2022")), (VALIDATION, ("2023",)), (TEST, ("2024",))]
        },
    }
    write_json(folder / "protocolo.json", summary)
    if len(labels) < 2:
        raise ValueError("Bloqueio experimental: menos de duas categorias atingem os mínimos.")
    key = private_key(folder)
    records = [
        {**row, "id": opaque(key, row["odino"])} for row in retained if row["categoria"] in labels
    ]
    assert_disjoint(records)
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Colisão nos identificadores opacos.")
    write_json(folder / "preparados.json", records)
    return records, summary


def select_period(records: list[dict], split: str) -> list[dict]:
    return [row for row in records if row["periodo"] == split]


def stratified(
    rows: list[dict], size: int, minimum: int, seed: int = SEED,
) -> list[dict]:
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda case: case["odino"]):
        groups[row["categoria"]].append(row)
    size = min(size, len(rows))
    allocations = {label: min(minimum, len(group)) for label, group in groups.items()}
    if size < sum(allocations.values()):
        raise ValueError("A amostra disponível não comporta o mínimo por categoria.")
    priorities = {label: size * len(group) for label, group in groups.items()}
    while sum(allocations.values()) < size:
        available = [label for label in groups if allocations[label] < len(groups[label])]
        label = min(available, key=lambda key: (allocations[key] * len(rows) - priorities[key], key))
        allocations[label] += 1
    rng = random.Random(seed)
    sample = [
        row for label in sorted(groups) for row in rng.sample(groups[label], allocations[label])
    ]
    rng.shuffle(sample)
    return sample


def public_cases(rows: list[dict]) -> list[dict]:
    return [{"id": row["id"], "categoria": row["categoria"]} for row in rows]
