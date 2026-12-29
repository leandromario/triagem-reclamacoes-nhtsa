"""Triagem de reclamações automotivas da NHTSA."""

import argparse
import json
from pathlib import Path
from urllib.error import URLError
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
    args = parser.parse_args()
    try:
        if args.command == "obter-dados":
            source_path = Path("data/fonte.json")
            expected = None
            if source_path.is_file() and not args.nova_versao:
                expected = read_json(source_path)
            result = acquire(args.local, original=args.arquivo, expected=expected)
        else:
            folder, source = active_source(args.local)
            report = audit(folder, source)
            result = {"totais": report["totais"], "categorias_propostas": report["categorias_propostas"],
                      "bloqueio": report["bloqueio"]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, BadZipFile, URLError) as error:
        parser.exit(1, f"Erro: {error}\n")
