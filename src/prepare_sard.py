"""Преобразует исходные SARD-рамки в YOLO и делит данные на train/val/test."""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("SARD/source"), help="Папка после download_sard.py")
    parser.add_argument("--output", type=Path, default=Path("SARD"), help="Корень подготовленного датасета YOLO")
    args = parser.parse_args()
    csv_path = args.source / "sard_person_labels.csv"
    images_source = args.source / "images"
    if not csv_path.is_file() or not images_source.is_dir():
        parser.error("Исходные файлы не найдены. Сначала запустите python src/download_sard.py")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            grouped[row["filename"]].append(row)
    # Имена SARD имеют вид gss1, gss2, ...; естественная сортировка сохраняет порядок кадров.
    def frame_order(filename: str) -> tuple[str, int, int, str]:
        stem = Path(filename).stem
        match = re.match(r"^(.*?)(\d+)$", stem)
        return (match.group(1), 0, int(match.group(2)), stem) if match else (stem, 1, 0, stem)

    filenames = sorted(grouped, key=frame_order)
    if len(filenames) != 1981:
        parser.error(f"Ожидалось 1981 изображение в разметке, найдено {len(filenames)}")

    train_end = round(len(filenames) * 0.70)
    val_end = train_end + round(len(filenames) * 0.20)
    splits = {
        "train": filenames[:train_end],
        "val": filenames[train_end:val_end],
        "test": filenames[val_end:],
    }

    # Удаляем прошлые версии только созданных split-папок, чтобы старые файлы
    # не смешивались с новым порядковым разбиением.
    output_root = args.output.resolve()
    for folder in ("images", "labels"):
        for split in splits:
            split_dir = (output_root / folder / split).resolve()
            if output_root not in split_dir.parents:
                parser.error(f"Папка разбиения оказалась вне каталога датасета: {split_dir}")
            if split_dir.exists():
                shutil.rmtree(split_dir)

    total_boxes = 0
    for split, names in splits.items():
        for name in names:
            image_path = images_source / name
            image = cv2.imread(str(image_path))
            if image is None:
                parser.error(f"Не удалось открыть изображение: {image_path}")
            height_px, width_px = image.shape[:2]
            label_lines: list[str] = []
            for row in grouped[name]:
                if row["class"].strip().lower() != "person":
                    parser.error(f"Неожиданный класс в разметке: {row['class']}")
                xmin, ymin, xmax, ymax = (float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
                if not (0 <= xmin < xmax <= width_px and 0 <= ymin < ymax <= height_px):
                    parser.error(f"Некорректная рамка в {name}: {xmin}, {ymin}, {xmax}, {ymax}")
                center_x = (xmin + xmax) / (2 * width_px)
                center_y = (ymin + ymax) / (2 * height_px)
                box_width = (xmax - xmin) / width_px
                box_height = (ymax - ymin) / height_px
                label_lines.append(f"0 {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}")
            if not label_lines:
                parser.error(f"Нет рамок person для изображения: {name}")

            image_target = args.output / "images" / split / name
            label_target = args.output / "labels" / split / f"{Path(name).stem}.txt"
            image_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            if not image_target.exists():
                try:
                    image_target.hardlink_to(image_path)
                except OSError:
                    image_target.write_bytes(image_path.read_bytes())
            label_target.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            total_boxes += len(label_lines)

    data_yaml = yaml.safe_dump(
        {
            "path": str(args.output.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "Human"},
        },
        sort_keys=False,
        allow_unicode=True,
    )
    (args.output / "data.yaml").write_text(data_yaml, encoding="utf-8")
    split_dir = args.output / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, names in splits.items():
        (split_dir / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        print(f"{split}: {len(names)} изображений")
    print(f"Всего рамок person: {total_boxes}")
    print(f"YOLO data.yaml: {(args.output / 'data.yaml').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
