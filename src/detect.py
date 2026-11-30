"""Пакетный поиск людей на снимках БПЛА с тайлингом и CSV-отчетом."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def axis_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Возвращает позиции окон, включая край кадра без непокрытой полосы."""
    if length <= tile:
        return [0]
    step = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, length - tile + 1, step))
    final = length - tile
    if starts[-1] != final:
        starts.append(final)
    return starts


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS без зависимости от бинарной совместимости torchvision.ops."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    kept: list[int] = []
    while order.size:
        current = int(order[0])
        kept.append(current)
        rest = order[1:]
        if not rest.size:
            break
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        intersection = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[current] + areas[rest] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = rest[iou <= iou_threshold]
    return kept


def detect_image(model: YOLO, image: np.ndarray, tile_size: int, overlap: float, conf: float,
                 device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Детектирует на кадре целиком или по тайлам; возвращает исходные координаты."""
    height, width = image.shape[:2]
    # Модель обучена на целых кадрах SARD, уменьшенных до 640 px. Проверка на
    # SARD показала, что тайлы 640 px ухудшают результат на Full HD из-за смены
    # масштаба людей. Для Full HD сохраняем обучающий масштаб, а тайлим 2K+/4K.
    use_tiles = width > 2560 or height > 1440
    windows: list[tuple[int, int, int, int]] = []
    if use_tiles:
        for y in axis_starts(height, tile_size, overlap):
            for x in axis_starts(width, tile_size, overlap):
                windows.append((x, y, min(x + tile_size, width), min(y + tile_size, height)))
    else:
        windows = [(0, 0, width, height)]

    all_boxes: list[np.ndarray] = []
    all_scores: list[float] = []
    for x1, y1, x2, y2 in windows:
        tile = image[y1:y2, x1:x2]
        predict_args = {"source": tile, "conf": conf, "verbose": False}
        if device:
            predict_args["device"] = device
        result = model.predict(**predict_args)[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        # В кейсе SARD целевой класс Human имеет индекс 0.
        for box, score, cls in zip(boxes, scores, classes):
            if cls != 0 or score < conf:
                continue
            box[[0, 2]] += x1
            box[[1, 3]] += y1
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            all_boxes.append(box.astype(np.float32))
            all_scores.append(float(score))
    if not all_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    boxes_array = np.stack(all_boxes)
    scores_array = np.asarray(all_scores, dtype=np.float32)
    keep = nms(boxes_array, scores_array, 0.45)
    return boxes_array[keep], scores_array[keep]


def draw_detections(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Добавляет контрастные рамки и подписанные номера объектов."""
    output = image.copy()
    scale = max(1.0, min(image.shape[:2]) / 720.0)
    thickness = max(2, int(round(3 * scale)))
    font_scale = max(0.7, 0.75 * scale)
    for index, (box, score) in enumerate(zip(boxes, scores), 1):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 75, 255), thickness)
        label = f"#{index} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(0, y1 - th - baseline - 8)
        cv2.rectangle(output, (x1, top), (x1 + tw + 10, top + th + baseline + 8), (0, 75, 255), -1)
        cv2.putText(output, label, (x1 + 5, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Папка с исходными снимками")
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"), help="best.pt или best.onnx")
    parser.add_argument("--conf", type=float, default=0.5, help="Минимальная уверенность")
    parser.add_argument("--tile-size", type=int, default=640, help="Размер тайла для кадров выше Full HD")
    parser.add_argument("--overlap", type=float, default=0.2, help="Перекрытие тайлов от 0 до <1")
    parser.add_argument("--output-dir", type=Path, default=Path("output_images"))
    parser.add_argument("--report", type=Path, default=Path("report.csv"))
    parser.add_argument("--device", default=None, help="Устройство инференса: 0 для GPU или cpu; ONNX GPU требует onnxruntime-gpu")
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"Входная папка не существует: {args.input}")
    if not args.weights.is_file():
        parser.error(f"Файл весов не существует: {args.weights}. Сначала обучите модель или укажите --weights.")
    if not 0 <= args.conf <= 1:
        parser.error("--conf должен быть в диапазоне [0, 1]")
    if args.tile_size < 32:
        parser.error("--tile-size должен быть не меньше 32")
    if not 0 <= args.overlap < 1:
        parser.error("--overlap должен быть в диапазоне [0, 1)")
    image_paths = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        parser.error(f"В папке {args.input} нет файлов .jpg/.jpeg/.png")

    try:
        model = YOLO(str(args.weights))
    except Exception as exc:
        parser.error(f"Не удалось загрузить модель {args.weights}: {exc}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    found_frames = 0
    total_seconds = 0.0

    for index, image_path in enumerate(image_paths, 1):
        started = time.perf_counter()
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Предупреждение: не удалось прочитать {image_path}, пропуск", file=sys.stderr)
            total_seconds += time.perf_counter() - started
            continue
        boxes, scores = detect_image(model, image, args.tile_size, args.overlap, args.conf, args.device)
        elapsed = time.perf_counter() - started
        total_seconds += elapsed
        count = len(boxes)
        if count:
            found_frames += 1
            rendered = draw_detections(image, boxes, scores)
            destination = args.output_dir / image_path.name
            if not cv2.imwrite(str(destination), rendered):
                print(f"Предупреждение: не удалось сохранить {destination}", file=sys.stderr)
        if count:
            for box, score in zip(boxes, scores):
                center_x = (float(box[0]) + float(box[2])) / 2
                center_y = (float(box[1]) + float(box[3])) / 2
                rows.append({"имя_файла": image_path.name, "количество_найденных_людей": count,
                             "координаты_центра_рамки": f"({center_x:.1f}, {center_y:.1f})",
                             "уверенность_модели": f"{score:.4f}"})
        else:
            rows.append({"имя_файла": image_path.name, "количество_найденных_людей": 0,
                         "координаты_центра_рамки": "", "уверенность_модели": ""})
        print(f"[{index}/{len(image_paths)}] {image_path.name}: {count} чел., {elapsed*1000:.0f} мс")

    columns = ["имя_файла", "количество_найденных_людей", "координаты_центра_рамки", "уверенность_модели"]
    with report_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    processed = len(image_paths)
    print("\nОбработка завершена.")
    print(f"Обработано кадров: {processed}")
    print(f"Кадров с найденными людьми: {found_frames}")
    print(f"Среднее время обработки кадра: {total_seconds / processed * 1000:.1f} мс")
    print(f"Отчет: {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
