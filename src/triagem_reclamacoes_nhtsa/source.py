"""Aquisição e identificação do arquivo oficial da NHTSA."""

import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .storage import digest, read_json, write_json

ARCHIVE = "COMPLAINTS_RECEIVED_2020-2024.zip"
SOURCE_URL = "https://static.nhtsa.gov/odi/ffdd/cmpl/" + ARCHIVE
DICTIONARY_URL = "https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt"


def inspect_zip(path: Path) -> str:
    with ZipFile(path) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        if len(files) != 1 or Path(files[0].filename).suffix.lower() not in {".txt", ".tsv"}:
            raise ValueError("O ZIP deve conter exatamente um arquivo tabulado.")
        damaged = archive.testzip()
        if damaged is not None:
            raise ValueError("O arquivo tabulado falhou na verificação de integridade do ZIP.")
        return files[0].filename


def active_source(local: Path) -> tuple[Path, dict]:
    sha = read_json(local / "fonte-ativa.json")["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", sha):
        raise ValueError("Identificação inválida da fonte ativa.")
    folder = local / sha
    manifest = read_json(folder / "fonte.json")
    if manifest["sha256"] != sha:
        raise ValueError("O manifesto ativo diverge da pasta da fonte.")
    return folder, manifest


def acquire(
    local: Path,
    *,
    original: Path | None = None,
    expected: dict | None = None,
) -> dict:
    local.mkdir(parents=True, exist_ok=True)
    if expected is not None and original is None:
        cached = local / expected["sha256"] / ARCHIVE
        if cached.is_file():
            original = cached

    with tempfile.TemporaryDirectory(dir=local) as temporary:
        candidate = Path(temporary) / ARCHIVE
        if original is None:
            with urlopen(SOURCE_URL, timeout=120) as remote, candidate.open("wb") as output:
                shutil.copyfileobj(remote, output)
        else:
            shutil.copyfile(original, candidate)
        sha = digest(candidate)
        if expected is not None and sha != expected["sha256"]:
            raise ValueError(
                f"Checksum divergente: esperado {expected['sha256']}, obtido {sha}. "
                "Use --arquivo para a cópia original ou --nova-versao para outro experimento."
            )

        manifest = {
            "url": SOURCE_URL,
            "obtido_em_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": candidate.stat().st_size,
            "sha256": sha,
            "arquivo_interno": inspect_zip(candidate),
            "dicionario_url": DICTIONARY_URL,
        }
        folder = local / sha
        folder.mkdir(exist_ok=True)
        saved = folder / "fonte.json"
        previous = expected or (read_json(saved) if saved.is_file() else None)
        if previous is not None:
            if any(manifest[key] != previous[key] for key in manifest if key != "obtido_em_utc"):
                raise ValueError("Os metadados do ZIP divergem do manifesto existente.")
            manifest = previous
        os.replace(candidate, folder / ARCHIVE)
        write_json(saved, manifest)
        write_json(local / "fonte-ativa.json", {"sha256": sha})
    return manifest
