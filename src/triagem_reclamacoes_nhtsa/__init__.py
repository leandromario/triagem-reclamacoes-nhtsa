"""Triagem de reclamações automotivas da NHTSA."""

import argparse
import json
import os
from pathlib import Path
from zipfile import BadZipFile

from .audit import audit
from .source import acquire, active_source
from .storage import read_json


def main() -> None:
    parser = argparse.ArgumentParser(prog="triagem", description=__doc__)
    parser.add_argument("--local", type=Path, default=Path("local"))
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("obter-dados", help="Obtém e identifica o ZIP da NHTSA")
    download.add_argument("--arquivo", type=Path, help="Cópia local do ZIP oficial")
    download.add_argument("--nova-versao", action="store_true", help="Aceita outro SHA-256")
    commands.add_parser("auditar-dados", help="Audita o arquivo ativo")
    commands.add_parser("validar-classicos", help="Prepara os períodos e escolhe a regressão")
    commands.add_parser("pilotar-llm", help="Executa o piloto comum de 2023 com os dois LLMs")
    evaluation = commands.add_parser("avaliar", help="Congela o teste e roda os três métodos")
    evaluation.add_argument("--saida", type=Path, default=Path("resultados"))
    validation = commands.add_parser("validar-pacote", help="Recalcula e confere as métricas versionadas")
    validation.add_argument("--pacote", type=Path, default=Path("resultados"))
    report = commands.add_parser("gerar-relatorio", help="Valida o pacote e gera HTML, figura e métricas")
    report.add_argument("--pacote", type=Path, default=Path("resultados"))
    report.add_argument("--saida", type=Path, default=Path("_site"))
    args = parser.parse_args()
    try:
        if args.command == "obter-dados":
            source_path = Path("data/fonte.json")
            expected = None
            if source_path.is_file() and not args.nova_versao:
                expected = read_json(source_path)
            result = acquire(args.local, original=args.arquivo, expected=expected)
        elif args.command in {"validar-pacote", "gerar-relatorio"}:
            from .evaluation import validate_package

            source = read_json(Path("data/fonte.json"))
            classical, pilot_data, manifest, metrics, comparison = validate_package(args.pacote, source)
            if args.command == "gerar-relatorio":
                from .report import build

                build(args.saida, source, classical, pilot_data, manifest, metrics, comparison)
            result = {"casos": len(manifest["casos"]),
                      "f1_macro": {name: score["f1_macro"] for name, score in metrics.items()},
                      "diferenca_f1_macro": comparison["f1_macro"]["diferenca"]}
        else:
            folder, source = active_source(args.local)
            if args.command == "auditar-dados":
                report = audit(folder, source)
                result = {"totais": report["totais"], "categorias_propostas": report["categorias_propostas"],
                          "bloqueio": report["bloqueio"]}
            elif args.command == "validar-classicos":
                from .classical import validate_classical
                from .protocol import prepare

                records, summary = prepare(folder, source)
                report = validate_classical(folder, records, summary)
                result = {"categorias": report["categorias"], "peso_escolhido": report["peso_escolhido"],
                          "f1_macro": {name: score["f1_macro"]
                                       for name, score in report["validacao_2023"].items()}}
            else:
                from .llm import Ollama, pilot
                from .storage import digest

                classical = read_json(folder / "classicos.json")
                if digest(folder / "preparados.json") != classical["preparados_sha256"]:
                    raise ValueError("A base preparada diverge da validação clássica.")
                client = Ollama(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
                if args.command == "pilotar-llm":
                    report = pilot(folder, classical, read_json(folder / "preparados.json"), client)
                    result = {"modelo_escolhido": report["modelo_escolhido"],
                              "modelos": {name: data["operacao"] for name, data in report["modelos"].items()}}
                else:
                    from .evaluation import evaluate

                    report = evaluate(folder, source, args.saida, client)
                    result = {name: {"f1_macro": item["f1_macro"], "casos": item["casos"]}
                              for name, item in report.items()}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, BadZipFile, KeyError, TypeError) as error:
        parser.exit(1, f"Erro: {error}\n")
