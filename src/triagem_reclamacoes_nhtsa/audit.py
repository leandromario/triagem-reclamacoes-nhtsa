"""Leitura do esquema oficial e auditoria da unidade de reclamação."""

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

from .source import ARCHIVE
from .storage import digest, write_json

POSITIONS = {"CMPLID": 0, "ODINO": 1, "COMPDESC": 11, "LDATE": 16, "CDESCR": 19, "PROD_TYPE": 45}
WIDTHS = {49, 51}
YEARS = range(2020, 2025)
UNKNOWN = "indeterminado"
GENERAL_COMPONENTS = {
    "UNKNOWN", "UNKNOWN OR OTHER", "OTHER", "OTHER/I AM NOT SURE",
    "OTHER / I AM NOT SURE", "UNSPECIFIED", "N/A", "NA", "NONE",
}
EMPTY_TEXT = {"", "N/A", "NA", "NONE", "UNKNOWN", "NOT AVAILABLE"}


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def date_value(value: str) -> date | None:
    if re.fullmatch(r"[0-9]{8}", value):
        try:
            return date(int(value[:4]), int(value[4:6]), int(value[6:]))
        except ValueError:
            pass
    return None


def year_bucket(value: date | None) -> str:
    return str(value.year) if value else UNKNOWN


def get_schema(first: list[str]) -> tuple[bool, dict[str, int]]:
    names = [cell.strip().upper() for cell in first]
    if set(names).intersection(POSITIONS):
        missing = set(POSITIONS).difference(names)
        if missing or len(names) != len(set(names)) or len(names) not in WIDTHS:
            raise ValueError(f"Cabeçalho não reconhecido. Campos obrigatórios ausentes: {sorted(missing)}.")
        return True, {name: names.index(name) for name in POSITIONS}
    if len(first) not in WIDTHS or not all(first[index].strip().isdigit() for index in (0, 1)):
        raise ValueError("Esquema sem cabeçalho não reconhecido; esperado o leiaute CMPL de 49 ou 51 campos.")
    return False, POSITIONS


@dataclass
class Complaint:
    rows: int = 0
    dates: set[date | None] = field(default_factory=set)
    components: set[str] = field(default_factory=set)
    descriptions: dict[str, str] = field(default_factory=dict)

    def add(self, receipt: date | None, component: str, description: str) -> None:
        self.rows += 1
        self.dates.add(receipt)
        self.components.add(normalize(component).upper())
        text = normalize(description)
        if text.upper() not in EMPTY_TEXT and any(character.isalnum() for character in text):
            key = text.casefold()
            self.descriptions[key] = min(self.descriptions.get(key, text), text)

    def issues(self) -> list[str]:
        reasons = []
        if None in self.dates:
            reasons.append("data_invalida")
        if len(self.dates - {None}) > 1:
            reasons.append("datas_conflitantes")
        if any(value.year not in YEARS for value in self.dates - {None}):
            reasons.append("data_fora_do_periodo")
        if len(self.components - {""}) > 1:
            reasons.append("componentes_multiplos")
        if "" in self.components:
            reasons.append("componente_ausente")
        if self.components.intersection(GENERAL_COMPONENTS):
            reasons.append("componente_generico")
        if not self.descriptions:
            reasons.append("descricao_ausente")
        elif len(self.descriptions) > 1:
            reasons.append("descricoes_conflitantes")
        return reasons

    def year(self) -> str:
        years = {value.year for value in self.dates if value is not None}
        return str(next(iter(years))) if len(years) == 1 else UNKNOWN


def category_candidates(counts: dict, limit: int = 5) -> list[dict]:
    train = Counter()
    for year in ("2020", "2021", "2022"):
        train.update(counts.get(year, {}))
    validation = counts.get("2023", {})
    ranked = sorted(train, key=lambda label: (-train[label], label))[:limit]
    return [
        {"categoria": label, "treino": train[label], "validacao": validation.get(label, 0),
         "teste_elegivel": counts.get("2024", {}).get(label, 0),
         "selecionada": train[label] >= 100 and validation.get(label, 0) >= 10}
        for label in ranked
    ]


def count_table(counts: Counter) -> dict:
    table = defaultdict(dict)
    for (year, label), total in sorted(counts.items()):
        table[year][label] = total
    return dict(table)


def audit(folder: Path, source: dict) -> dict:
    path = folder / ARCHIVE
    if digest(path) != source["sha256"]:
        raise ValueError("O checksum do ZIP diverge do manifesto.")
    groups = defaultdict(Complaint)
    rows = Counter()
    malformed = []
    with ZipFile(path) as archive, archive.open(source["arquivo_interno"]) as stream:
        first_raw = stream.readline()
        if not first_raw:
            raise ValueError("O arquivo tabulado da NHTSA está vazio.")
        encoding = "utf-8-sig" if first_raw.startswith(b"\xef\xbb\xbf") else "utf-8"
        first = first_raw.decode(encoding).rstrip("\r\n").split("\t")
        has_header, positions = get_schema(first)
        records = stream if has_header else chain((first_raw,), stream)
        for number, raw in enumerate(records, start=2 if has_header else 1):
            try:
                cells = raw.decode(encoding if number == 1 else "utf-8").rstrip("\r\n").split("\t")
            except UnicodeDecodeError:
                malformed.append({"linha": number, "motivo": "utf8_invalido"})
                rows[UNKNOWN, "malformada"] += 1
                continue
            if len(cells) != len(first):
                malformed.append({"linha": number, "motivo": "numero_de_campos", "campos": len(cells)})
                rows[UNKNOWN, "malformada"] += 1
                continue
            values = {name: cells[index].strip() for name, index in positions.items()}
            receipt = date_value(values["LDATE"])
            year = year_bucket(receipt)
            if values["PROD_TYPE"].upper() != "V":
                rows[year, "produto_diferente_de_veiculo"] += 1
            elif not re.fullmatch(r"[0-9]+", values["ODINO"]):
                rows[year, "odino_ausente_ou_invalido"] += 1
            else:
                rows[year, "veiculo_agrupado"] += 1
                groups[values["ODINO"]].add(receipt, values["COMPDESC"], values["CDESCR"])

    outcome = Counter()
    group_rows = Counter()
    diagnostics = Counter()
    categories = Counter()
    eligible = []
    for odi, group in groups.items():
        year = group.year()
        issues = group.issues()
        reason = issues[0] if issues else "elegivel"
        outcome[year, reason] += 1
        group_rows[year, reason] += group.rows
        for issue in issues:
            diagnostics[year, issue] += 1
        if not issues:
            label = next(iter(group.components))
            categories[year, label] += 1
            eligible.append({
                "odino": odi, "data": next(iter(group.dates)).isoformat(), "categoria": label,
                "descricao": next(iter(group.descriptions.values())),
            })

    grouped = sum(total for (_, kind), total in rows.items() if kind == "veiculo_agrupado")
    if grouped != group_rows.total() or len(groups) != outcome.total() or len(eligible) != categories.total():
        raise ValueError("As contagens da auditoria não reconciliam.")
    by_category = count_table(categories)
    candidates = category_candidates(by_category)
    report = {
        "fonte_sha256": source["sha256"],
        "esquema": {"cabecalho": has_header, "codificacao": encoding, "campos": len(first),
                    "posicoes_base_1": {key: index + 1 for key, index in positions.items()}},
        "totais": {"linhas_recebidas": rows.total(), "linhas_agrupadas": grouped,
                   "reclamacoes_agrupadas": len(groups), "reclamacoes_elegiveis": len(eligible)},
        "linhas_por_ano": count_table(rows),
        "linhas_por_ano_e_resultado_do_grupo": count_table(group_rows),
        "reclamacoes_por_ano_e_resultado": count_table(outcome),
        "diagnosticos_nao_exclusivos": count_table(diagnostics),
        "elegiveis_por_ano_e_categoria": by_category,
        "categorias_propostas": candidates,
        "bloqueio": sum(item["selecionada"] for item in candidates) < 2,
    }
    write_json(folder / "elegiveis.json", eligible)
    write_json(folder / "linhas-malformadas.json", malformed)
    write_json(folder / "auditoria.json", report)
    return report
