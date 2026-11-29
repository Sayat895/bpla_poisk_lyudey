"""Скачивает размеченные изображения SARD из публичного зеркала Hugging Face."""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from tqdm import tqdm

BASE_URL = "https://huggingface.co/datasets/ObjEarth/ObjEarth-Data/resolve/main/"
LABEL_CSV = "SARD-fixed/SARD/sard_person_labels.csv"
USER_AGENT = "bpla-poisk-lyudey/1.0"


def fetch(url: str, destination: Path, retries: int = 3) -> None:
    """Скачивает файл во временный путь и атомарно переименовывает его."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    last_error: Exception | None = None
    for _ in range(retries):
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            temporary.replace(destination)
            return
        except Exception as exc:  # повторяем сетевые ошибки, не оставляя неполный файл
            last_error = exc
            temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Не удалось скачать {url}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("SARD/source"), help="Папка исходных данных")
    parser.add_argument("--workers", type=int, default=12, help="Число параллельных загрузок")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 32:
        parser.error("--workers должен быть от 1 до 32")

    images_dir = args.output / "images"
    csv_path = args.output / "sard_person_labels.csv"
    try:
        fetch(BASE_URL + quote(LABEL_CSV, safe="/") + "?download=true", csv_path)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        required = {"filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"}
        if not rows or not required.issubset(rows[0]):
            raise ValueError("В SARD не найдена ожидаемая таблица разметки person")
        filenames = sorted({row["filename"] for row in rows})
        if len(filenames) != 1981:
            raise ValueError(f"Ожидалось 1981 размеченное изображение, найдено {len(filenames)}")
        if any(row["class"].strip().lower() != "person" for row in rows):
            raise ValueError("В таблице есть классы, отличные от person")

        futures = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for filename in filenames:
                remote_path = f"SARD-fixed/SARD/{filename}"
                url = BASE_URL + quote(remote_path, safe="/") + "?download=true"
                futures.append(pool.submit(fetch, url, images_dir / filename))
            with tqdm(total=len(futures), desc="Изображения SARD", unit="файл") as progress:
                for future in as_completed(futures):
                    future.result()
                    progress.update(1)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ошибка загрузки SARD: {exc}", file=sys.stderr)
        return 1

    print(f"Размеченных изображений: {len(filenames)}")
    print(f"Рамок person: {len(rows)}")
    print(f"Файлы сохранены в: {args.output.resolve()}")
    print("Источник: https://huggingface.co/datasets/ObjEarth/ObjEarth-Data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
