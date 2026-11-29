"""Анализ датасета SARD и размеров объектов в YOLO-разметке."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def find_images(root: Path) -> list[Path]:
    """Рекурсивно находит изображения в папке."""
    # В корне проекта могут лежать исходные архивы; анализируем только YOLO-папку images/.
    image_root = root / "images" if (root / "images").is_dir() else root
    return sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def label_path(image: Path, dataset_root: Path) -> Path:
    """Преобразует путь images/... в labels/... (стандартная структура YOLO)."""
    relative = image.relative_to(dataset_root)
    parts = list(relative.parts)
    for i, part in enumerate(parts):
        if part.lower() == "images":
            parts[i] = "labels"
            return dataset_root.joinpath(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def analyze(root: Path) -> None:
    images = find_images(root)
    if not images:
        raise ValueError(f"В {root} не найдены изображения .jpg/.jpeg/.png")

    counts: Counter[str] = Counter()
    areas: list[float] = []
    bad: list[str] = []
    missing_labels = 0
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            bad.append(f"Не удалось прочитать изображение: {image_path}")
            continue
        height, width = image.shape[:2]
        label = label_path(image_path, root)
        if not label.exists():
            missing_labels += 1
            continue
        for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            try:
                if len(fields) != 5:
                    raise ValueError("ожидалось 5 значений")
                cls = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if cls != 0:
                    bad.append(f"{label}:{line_no}: класс {cls}, ожидался 0 (Human)")
                if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                    raise ValueError("координаты должны быть в [0,1], ширина и высота > 0")
                counts["Human"] += 1
                areas.append(w * h * 100)  # YOLO-нормировка делает это долей площади кадра.
            except (ValueError, OverflowError) as exc:
                bad.append(f"{label}:{line_no}: некорректная строка ({exc})")

    print(f"Изображений: {len(images)}")
    print(f"Изображений без label-файла: {missing_labels}")
    print(f"Объектов класса 0 (Human): {len(areas)}")
    if areas:
        for threshold in (1, 2):
            count = sum(a < threshold for a in areas)
            print(f"Площадь bbox < {threshold}% кадра: {count}/{len(areas)} ({100*count/len(areas):.1f}%)")
        print(f"Площадь bbox, медиана: {sorted(areas)[len(areas)//2]:.3f}% кадра")
    if bad:
        print(f"Ошибок разметки/чтения: {len(bad)}")
        for item in bad[:30]:
            print(f"  - {item}")
        if len(bad) > 30:
            print(f"  ... и еще {len(bad)-30}")
    else:
        print("Ошибок формата разметки не найдено.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Корень датасета SARD")
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f"Папка датасета не существует: {args.data}")
    try:
        analyze(args.data.resolve())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
