"""Подготовить ZIP для Colab или извлечь только веса для запуска сервиса."""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ROOT / "model" / "parts"
ARCHIVE = "Lab8_poetry.zip"
ARCHIVE_SHA = "94efd008148d2bcdf5a3b5cbc35464c4a7c71a91ec7354f84f8156c0cbf182dc"
WEIGHTS_SHA = "0ff16f51c8b8b23753d821156eed59bf73a781d6b9dea349654245a25a17bc65"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assemble(out):
    parts = [PARTS / f"{ARCHIVE}.{i:03d}" for i in range(1, 17)]
    missing = [part.name for part in parts if not part.is_file()]
    if missing:
        raise SystemExit("Не хватает файлов из model/parts: " + ", ".join(missing))
    with out.open("wb") as target:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, target, 1024 * 1024)
    if digest(out) != ARCHIVE_SHA:
        raise SystemExit("Контрольная сумма ZIP не совпала. Проверьте части в model/parts.")


def prepare(weights_only=False):
    target = ROOT / "model/model.safetensors" if weights_only else ROOT / ARCHIVE
    expected = WEIGHTS_SHA if weights_only else ARCHIVE_SHA
    if target.exists():
        if digest(target) != expected:
            raise SystemExit(f"Файл {target} отличается от оригинала. Переименуйте его перед повторным запуском.")
        return target
    # Временные файлы находятся на том же диске. Незавершённая сборка не попадёт в проект.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".prepare-") as tmp:
        bundle = Path(tmp) / ARCHIVE
        assemble(bundle)
        if weights_only:
            weights = Path(tmp) / target.name
            with zipfile.ZipFile(bundle) as z, z.open("lab8/model/model.safetensors") as source:
                with weights.open("wb") as dest:
                    shutil.copyfileobj(source, dest, 1024 * 1024)
            if digest(weights) != WEIGHTS_SHA:
                raise SystemExit("Контрольная сумма весов не совпала.")
            weights.replace(target)
        else:
            bundle.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-only", action="store_true", help="Извлечь только model/model.safetensors")
    args = parser.parse_args()
    print("Файл проверен и готов:", prepare(args.weights_only))
