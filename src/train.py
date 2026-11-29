"""Обучение YOLO11s на датасете SARD с экспортом лучших весов."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Путь к data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Например: 0, cpu")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default="sard_yolo11s")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Не найден файл конфигурации: {args.data}")
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
        parser.error("epochs, imgsz и batch должны быть положительными (imgsz >= 32)")

    model = YOLO("yolo11s.pt")
    train_args = dict(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, project=str(args.project), name=args.name, exist_ok=True,
        degrees=90.0, fliplr=0.5, flipud=0.5,
        hsv_s=0.7, hsv_v=0.4,  # цветовые изменения имитируют освещение/облачность
        close_mosaic=10, workers=4, save=True, plots=True,
    )
    if args.device:
        train_args["device"] = args.device
    result = model.train(**train_args)
    best_source = Path(result.save_dir) / "weights" / "best.pt"
    if not best_source.is_file():
        raise FileNotFoundError(f"Обучение не создало best.pt: {best_source}")
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_target = weights_dir / "best.pt"
    shutil.copy2(best_source, best_target)
    print(f"Лучшие веса: {best_target.resolve()}")

    # Экспорт именно лучшего чекпойнта; Ultralytics возвращает путь к созданному ONNX.
    best_model = YOLO(str(best_target))
    exported = best_model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=False)
    exported_path = Path(exported)
    onnx_target = weights_dir / "best.onnx"
    if exported_path.resolve() != onnx_target.resolve():
        shutil.copy2(exported_path, onnx_target)
    print(f"ONNX-модель: {onnx_target.resolve()}")


if __name__ == "__main__":
    main()
