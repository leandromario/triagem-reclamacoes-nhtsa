"""Congelamento, inferência final e validação do pacote de avaliação."""

from collections import Counter
from math import floor, isfinite
from pathlib import Path
import re

from .classical import BASELINE, LLM, METHODS, TFIDF, fit_predict
from .comparison import paired_comparison
from .llm import FAILURES, MODELS, Ollama, examples_from_train, rank_models, run_cases
from .metrics import classification, operations
from .protocol import SEED, TEST, public_cases, select_period, stratified
from .storage import digest, read_json, write_json


def evaluation_budget(p90: float, support: dict[str, int]) -> dict:
    if not isfinite(p90) or p90 <= 0:
        raise ValueError("A latência p90 do piloto deve ser positiva e finita.")
    seconds = 30 * 60
    margin = 0.20
    usable = int(seconds * (1 - margin))
    capacity = floor(usable / p90)
    minimum = sum(min(10, total) for total in support.values())
    return {
        "orcamento_s": seconds, "margem": margin, "tempo_util_s": usable,
        "p90_piloto_s": p90, "capacidade_estimada": capacity,
        "minimo_por_categoria": 10, "minimo_total": minimum,
        "tamanho": min(capacity, sum(support.values())),
    }


def freeze_test(folder: Path, classical: dict, pilot: dict, records: list[dict]) -> tuple[dict, list[dict]]:
    labels = classical["categorias"]
    support = classical["suporte"][TEST]
    winner = pilot["modelo_escolhido"]
    budget = evaluation_budget(pilot["modelos"][winner]["operacao"]["p90_s"], support)
    if budget["tamanho"] < budget["minimo_total"] or not budget["tamanho"]:
        write_json(folder / "bloqueio-teste.json", {"modelo": winner, "orcamento": budget})
        raise ValueError("Bloqueio experimental: o orçamento do LLM não cobre a amostra mínima.")

    rows = stratified(select_period(records, TEST), budget["tamanho"], budget["minimo_por_categoria"])
    manifest = {
        "fonte_sha256": classical["fonte_sha256"],
        "piloto_sha256": digest(folder / "piloto.json"),
        "ano": 2024, "semente": SEED, "categorias": labels, "modelo": winner,
        "suporte_elegivel": support, "orcamento": budget, "casos": public_cases(rows),
    }
    path = folder / "teste.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("Os dados atuais divergem do manifesto de teste congelado.")
    else:
        write_json(path, manifest)
    return manifest, rows


def evaluate(folder: Path, source: dict, output: Path, client: Ollama) -> dict:
    classical = read_json(folder / "classicos.json")
    pilot = read_json(folder / "piloto.json")
    prepared = folder / "preparados.json"
    if (
        classical["fonte_sha256"] != source["sha256"]
        or classical["preparados_sha256"] != digest(prepared)
        or any(pilot[key] != classical[key] for key in ("categorias", "fonte_sha256", "preparados_sha256"))
    ):
        raise ValueError("Incompatibilidade entre fonte, protocolo e piloto.")
    model = pilot["modelo_escolhido"]
    labels = classical["categorias"]
    metadata = client.metadata((model,))
    same_runtime = all(
        metadata[key] == pilot["ambiente"][key] for key in ("ollama", "sistema", "arquitetura", "python")
    )
    if not same_runtime or metadata["modelos"][model] != pilot["ambiente"]["modelos"][model]:
        raise ValueError("O modelo ou runtime diverge do piloto.")
    records = read_json(prepared)
    examples = examples_from_train(records, labels)
    if public_cases(examples) != pilot["exemplos"]:
        raise ValueError("Os exemplos de treino divergem do piloto.")
    manifest, rows = freeze_test(folder, classical, pilot, records)
    manifest_hash = digest(folder / "teste.json")
    output_data = {"teste_sha256": manifest_hash, "metodos": {}}

    train = [row for row in records if row["periodo"] != TEST]
    for method in (BASELINE, TFIDF):
        predictions, timing = fit_predict(method, classical["peso_escolhido"], train, rows)
        output_data["metodos"][method] = {"previsoes": predictions, "operacao": timing}

    identity = {"teste_sha256": manifest_hash, "piloto_sha256": manifest["piloto_sha256"]}
    predictions = run_cases(client, model, labels, examples, rows, folder / "execucao-teste", identity)
    output_data["metodos"][LLM] = {"previsoes": predictions, "operacao": operations(predictions)}

    summary = summarize(manifest, output_data)
    comparison = paired_comparison(manifest["casos"], output_data["metodos"], labels)
    for name, data in [
        ("classicos", classical), ("piloto", pilot), ("teste", manifest),
        ("previsoes", output_data), ("metricas", summary), ("comparacao", comparison),
    ]:
        write_json(output / f"{name}.json", data)
    return summary


def validate_cases(cases: list[dict], labels: list[str]) -> None:
    if not cases or any(
        set(row) != {"id", "categoria"} or not re.fullmatch(r"[a-f0-9]{32}", row["id"])
        or row["categoria"] not in labels for row in cases
    ):
        raise ValueError("O manifesto contém IDs ou categorias inválidas.")
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("O manifesto contém IDs repetidos.")


def valid_seconds(value) -> bool:
    return type(value) in {float, int} and isfinite(value) and value >= 0


def validate_llm(predictions: list[dict]) -> None:
    fields = {"id", "previsao", "falha", "latencia_s", "tokens_entrada", "tokens_saida"}
    for row in predictions:
        if (
            set(row) != fields or not valid_seconds(row["latencia_s"])
            or row["falha"] not in {*FAILURES, None}
            or (row["previsao"] is None) != (row["falha"] is not None)
        ):
            raise ValueError("Registro de inferência do LLM inválido.")
        for field in ("tokens_entrada", "tokens_saida"):
            value = row[field]
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Contagem de tokens inválida.")


def summarize(manifest: dict, output_data: dict) -> dict:
    cases, labels = manifest["casos"], manifest["categorias"]
    validate_cases(cases, labels)
    methods = output_data["metodos"]
    if set(methods) != set(METHODS):
        raise ValueError("O pacote precisa ter exatamente os três métodos da comparação.")
    report = {}
    for method in METHODS:
        predictions = methods[method]["previsoes"]
        performance = classification(cases, predictions, labels)
        timing = methods[method]["operacao"]
        if method == LLM:
            validate_llm(predictions)
            if timing != operations(predictions):
                raise ValueError("As métricas operacionais do LLM divergem das previsões.")
        else:
            if any(set(row) != {"id", "previsao"} or row["previsao"] is None for row in predictions):
                raise ValueError("Previsão clássica ausente ou inválida.")
            if any(not valid_seconds(timing[key]) for key in ("ajuste_s", "inferencia_s")):
                raise ValueError("Tempos dos métodos clássicos inválidos.")
            if method == BASELINE and {row["previsao"] for row in predictions} != {timing["classe_majoritaria"]}:
                raise ValueError("O baseline deve prever somente a classe majoritária.")
        report[method] = {**performance, "operacao": timing}
    return report


def validate_package(output: Path, source: dict) -> tuple[dict, dict, dict, dict, dict]:
    classical = read_json(output / "classicos.json")
    pilot_path, test_path = output / "piloto.json", output / "teste.json"
    pilot = read_json(pilot_path)
    manifest = read_json(test_path)
    predictions = read_json(output / "previsoes.json")
    labels = manifest["categorias"]
    if len(labels) < 2 or len(labels) > 5 or len(set(labels)) != len(labels):
        raise ValueError("Lista de categorias congeladas inválida.")
    if any(
        data["fonte_sha256"] != source["sha256"] or data["categorias"] != labels
        for data in (classical, pilot, manifest)
    ):
        raise ValueError("O pacote diverge da fonte publicada ou das categorias congeladas.")
    if manifest["piloto_sha256"] != digest(pilot_path) or predictions["teste_sha256"] != digest(test_path):
        raise ValueError("O piloto ou o manifesto congelado foram alterados.")
    if classical["preparados_sha256"] != pilot["preparados_sha256"]:
        raise ValueError("O piloto diverge do conjunto preparado.")
    for cases in (pilot["casos"], pilot["exemplos"], manifest["casos"]):
        validate_cases(cases, labels)
    if Counter(case["categoria"] for case in pilot["exemplos"]) != Counter(labels):
        raise ValueError("O piloto precisa de um exemplo por classe.")
    all_ids = [case["id"] for part in (pilot["casos"], pilot["exemplos"], manifest["casos"]) for case in part]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Treino, piloto e teste precisam de IDs distintos.")
    if set(pilot["modelos"]) != set(MODELS):
        raise ValueError("Os dois candidatos do piloto são obrigatórios.")
    for item in pilot["modelos"].values():
        rows = item["previsoes"]
        validate_llm(rows)
        if item["operacao"] != operations(rows) or item["metricas"] != classification(pilot["casos"], rows, labels):
            raise ValueError("O relatório do piloto diverge das previsões registradas.")
    winner = rank_models(pilot["modelos"])
    support = classical["suporte"][TEST]
    budget = evaluation_budget(pilot["modelos"][winner]["operacao"]["p90_s"], support)
    actual = Counter(case["categoria"] for case in manifest["casos"])
    if (
        winner != pilot["modelo_escolhido"] or winner != manifest["modelo"]
        or manifest["semente"] != SEED or manifest["ano"] != 2024
        or manifest["suporte_elegivel"] != support or set(support) != set(labels)
        or manifest["orcamento"] != budget or len(manifest["casos"]) != budget["tamanho"]
        or any(not min(10, n) <= actual[label] <= n for label, n in support.items())
    ):
        raise ValueError("O teste diverge da seleção reproduzível e do orçamento do piloto.")
    report = summarize(manifest, predictions)
    if read_json(output / "metricas.json") != report:
        raise ValueError("As métricas finais versionadas divergem das previsões.")
    comparison = paired_comparison(manifest["casos"], predictions["metodos"], labels)
    if read_json(output / "comparacao.json") != comparison:
        raise ValueError("O intervalo versionado diverge das previsões.")
    return classical, pilot, manifest, report, comparison
