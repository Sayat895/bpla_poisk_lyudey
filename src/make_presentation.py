"""Создаёт короткую презентацию по фактическим результатам проекта."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "SARD_final" / "presentation.pptx"
PREVIOUS_PRESENTATION = ROOT / "results" / "SARD_official_eval" / "presentation.pptx"
NAVY = RGBColor(22, 39, 62)
ORANGE = RGBColor(241, 91, 48)
LIGHT = RGBColor(246, 248, 251)
TEXT = RGBColor(36, 49, 64)
MUTED = RGBColor(91, 106, 123)


def add_text(slide, x, y, width, height, text, size=20, color=TEXT, bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.02)
    frame.margin_right = Inches(0.02)
    frame.text = text
    for paragraph in frame.paragraphs:
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = color
    return box


def new_slide(prs, title: str, number: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = LIGHT
    add_text(slide, 0.7, 0.42, 11.5, 0.55, title, 27, NAVY, True)
    add_text(slide, 12.15, 0.48, 0.55, 0.3, f"{number:02}", 12, MUTED, True)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.15), Inches(11.95), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(220, 226, 233)
    line.line.fill.background()
    return slide


def main() -> None:
    metrics_path = ROOT / "weights" / "metrics_test.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    inference_path = ROOT / "results" / "SARD_final" / "inference_summary.json"
    inference = json.loads(inference_path.read_text(encoding="utf-8")) if inference_path.exists() else None
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # Титульный лист.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.85), Inches(0.14), Inches(5.8))
    band.fill.solid()
    band.fill.fore_color.rgb = ORANGE
    band.line.fill.background()
    add_text(slide, 1.25, 1.0, 10.7, 0.4, "УЧЕБНЫЙ ПРОЕКТ · КОМПЬЮТЕРНОЕ ЗРЕНИЕ", 13, RGBColor(255, 177, 145), True)
    add_text(slide, 1.25, 1.85, 10.9, 1.8,
             "Поисковый отряд:\nпоиск людей на снимках с БПЛА", 32, RGBColor(255, 255, 255), True)
    add_text(slide, 1.25, 4.25, 10.3, 0.45, "Будиков Саят · КСТУ · группа ИС-25-2с", 19, RGBColor(220, 229, 239))
    add_text(slide, 1.25, 5.05, 10.3, 0.7, "Модель YOLO11s · результат — снимки с рамками и таблица CSV", 16, RGBColor(220, 229, 239))

    slide = new_slide(prs, "Что делает программа", 2)
    items = [
        "Берёт фотографии с дрона в форматах JPG, JPEG и PNG.",
        "Большие снимки делит на части, чтобы лучше видеть мелкие объекты.",
        "Находит людей, объединяет повторные рамки и отмечает результат.",
        "Сохраняет снимки с людьми и таблицу с координатами и уверенностью.",
    ]
    for i, item in enumerate(items):
        y = 1.65 + i * 1.05
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.9), Inches(y + 0.08), Inches(0.18), Inches(0.18))
        dot.fill.solid(); dot.fill.fore_color.rgb = ORANGE; dot.line.fill.background()
        add_text(slide, 1.3, y, 10.9, 0.62, item, 20)

    slide = new_slide(prs, "Данные для обучения и проверки", 3)
    cards = [("1 981", "снимок с разметкой"), ("6 532", "рамки людей"), ("70 / 20 / 10%", "обучение / настройка / тест")]
    for i, (value, caption) in enumerate(cards):
        x = 0.9 + i * 4.05
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.75), Inches(3.55), Inches(1.55))
        card.fill.solid(); card.fill.fore_color.rgb = RGBColor(255, 255, 255)
        card.line.color.rgb = RGBColor(226, 231, 237)
        add_text(slide, x + 0.2, 1.95, 3.15, 0.55, value, 25, ORANGE, True)
        add_text(slide, x + 0.2, 2.62, 3.15, 0.4, caption, 15, MUTED)
    add_text(slide, 0.95, 4.0, 11.3, 1.2,
             "В наборе люди часто занимают небольшую часть кадра. Поэтому фотографии разбиты на обучающую, проверочную и отдельную тестовую части.", 19)
    add_text(slide, 0.95, 5.0, 11.3, 0.4,
             "98,4% рамок занимают меньше 1% кадра; медианная площадь — 0,086%.", 16, ORANGE, True)
    add_text(slide, 0.95, 5.55, 11.3, 0.5, "Разметка: один класс — человек. Источник SARD указан в README.", 15, MUTED)

    slide = new_slide(prs, "Как обучалась модель", 4)
    add_text(slide, 0.95, 1.7, 11.2, 0.7, "За основу взята YOLO11s. При обучении менялись поворот, отражение и цвет снимков.", 20)
    steps = [("1", "Подготовка разметки"), ("2", "Обучение на SARD"), ("3", "Проверка на тесте"), ("4", "Экспорт в ONNX")]
    for i, (num, label) in enumerate(steps):
        x = 0.95 + i * 3.05
        c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(3.0), Inches(0.62), Inches(0.62))
        c.fill.solid(); c.fill.fore_color.rgb = ORANGE; c.line.fill.background()
        add_text(slide, x + 0.19, 3.1, 0.25, 0.25, num, 15, RGBColor(255, 255, 255), True)
        add_text(slide, x, 3.85, 2.65, 0.8, label, 17, NAVY, True)
    add_text(slide, 0.95, 5.35, 11.3, 0.8,
             "Лучшие веса сохраняются в weights/best.pt. ONNX и тестовые метрики создаются после обучения.", 17, MUTED)

    slide = new_slide(prs, "Итоговая проверка", 5)
    if metrics:
        values = [
            ("Точность", metrics.get("precision", 0)),
            ("Полнота", metrics.get("recall", 0)),
            ("mAP50", metrics.get("map50", 0)),
            ("mAP50–95", metrics.get("map50_95", 0)),
        ]
        for i, (label, value) in enumerate(values):
            x = 0.95 + (i % 2) * 5.7
            y = 1.7 + (i // 2) * 1.35
            add_text(slide, x, y, 2.5, 0.42, label, 16, MUTED)
            add_text(slide, x + 2.65, y - 0.08, 2.2, 0.55, f"{float(value):.3f}", 25, ORANGE, True)
        add_text(slide, 0.95, 4.65, 11.2, 0.6,
                 f"Тестовая выборка: {metrics.get('images', '—')} снимков, {metrics.get('instances', '—')} размеченных людей.", 18)
        if inference:
            add_text(slide, 0.95, 5.15, 11.3, 0.45,
                     f"При пороге 0,5 люди найдены на {inference['pt']['frames_with_people']} из {inference['pt']['images']} кадров.", 15, ORANGE, True)
    else:
        add_text(slide, 0.95, 1.8, 11.2, 0.9, "Итоговые числа появятся здесь после обучения и проверки модели.", 21, ORANGE, True)
    add_text(slide, 0.95, 5.8, 11.3, 0.55,
             "Метрики рассчитаны на отдельной тестовой части набора. Для практической работы результат нужно проверить на новых снимках.", 16, MUTED)

    slide = new_slide(prs, "Результат и дальнейшая работа", 6)
    preview = ROOT / "results" / "SARD_final" / "preview.jpg"
    add_text(slide, 0.95, 1.65, 5.6, 0.8, "Программа отмечает найденных людей и записывает координаты рамок в CSV.", 18)
    for i, item in enumerate([
        "Снимки с найденными людьми сохраняются отдельно.",
        "CSV содержит имя файла, число людей, центры рамок и уверенность.",
        "Перед применением в поисковой операции результат должен проверить человек.",
    ]):
        add_text(slide, 1.05, 2.75 + i * 0.95, 5.6, 0.72, f"•  {item}", 17)
    if preview.is_file():
        image = cv2.imread(str(preview))
        if image is not None:
            height, width = image.shape[:2]
            picture_width = Inches(5.55)
            picture_height = int(picture_width * height / width)
            slide.shapes.add_picture(str(preview), Inches(6.8), Inches(2.0), width=picture_width, height=picture_height)
            add_text(slide, 6.8, 5.25, 5.5, 0.4, "Пример разметки на тестовом снимке SARD", 13, MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    # Обновляем и прежний путь файла презентации, которым уже пользовались.
    PREVIOUS_PRESENTATION.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT, PREVIOUS_PRESENTATION)
    print(f"Презентация сохранена: {OUT}")


if __name__ == "__main__":
    main()
