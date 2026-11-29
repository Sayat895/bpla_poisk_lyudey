"""Создает презентацию по проекту на шесть слайдов, включая титульный."""
from pathlib import Path

import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "SARD_official_eval"
OUT.mkdir(parents=True, exist_ok=True)


def make_chart() -> Path:
    """Сохраняет компактный график измеренных baseline-метрик."""
    labels = ["Точность", "Полнота", "mAP50", "mAP50-95"]
    values = [0.486, 0.251, 0.276, 0.089]
    fig, ax = plt.subplots(figsize=(7.3, 3.6))
    bars = ax.barh(labels, values, color=["#ff7043", "#ff8a65", "#ffab91", "#ffc4ad"], height=0.62)
    ax.set_xlim(0, 0.55)
    ax.invert_yaxis()
    ax.set_xlabel("Значение")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    path = OUT / "baseline_metrics.png"
    fig.savefig(path, dpi=180, transparent=True)
    plt.close(fig)
    return path


def add_text(slide, x, y, w, h, text, size=20, color=(30, 42, 56), bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = RGBColor(*color)
    return box


def add_bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(*color)


def add_heading(slide, kicker, title, number):
    add_text(slide, 0.65, 0.35, 11, 0.3, kicker.upper(), 11, (255, 92, 43), True)
    add_text(slide, 0.65, 0.72, 12, 0.62, title, 29, (17, 31, 54), True)
    add_text(slide, 12.15, 0.38, 0.55, 0.3, f"{number:02}", 11, (91, 106, 123), True)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.48), Inches(12), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(222, 228, 235)
    line.line.fill.background()


def add_bullets(slide, x, y, width, items, font_size=18, gap=0.62):
    for index, item in enumerate(items):
        yy = y + index * gap
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(yy + 0.11), Inches(0.11), Inches(0.11))
        dot.fill.solid()
        dot.fill.fore_color.rgb = RGBColor(255, 92, 43)
        dot.line.fill.background()
        add_text(slide, x + 0.25, yy, width - 0.25, 0.52, item, font_size)


def main():
    chart = make_chart()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Титульный слайд.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, (17, 31, 54))
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(0.85), Inches(0.14), Inches(5.7))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = RGBColor(255, 92, 43)
    stripe.line.fill.background()
    add_text(slide, 1.25, 1.0, 10.8, 0.42, "ПРАКТИЧЕСКАЯ РАБОТА · КОМПЬЮТЕРНОЕ ЗРЕНИЕ", 13, (255, 163, 132), True)
    add_text(slide, 1.25, 1.75, 11.2, 1.75,
             "Поисковый отряд:\nдетекция людей на аэрофотоснимках с БПЛА", 31, (255, 255, 255), True)
    add_text(slide, 1.25, 4.15, 9.8, 0.5, "Будиков Саят · КСТУ · группа ИС-25-2с", 19, (207, 218, 231))
    add_text(slide, 1.25, 5.05, 9.8, 0.55, "Модель YOLO11s · обработка фото · отчет CSV", 16, (207, 218, 231))
    add_text(slide, 1.25, 6.62, 10.8, 0.35, "Предварительные результаты проверки", 12, (255, 184, 157))

    # Pipeline.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, (246, 248, 251))
    add_heading(slide, "Задача", "Как программа ищет людей на снимках", 2)
    steps = [("01", "Снимки", "JPG · JPEG · PNG"), ("02", "Части кадра", "640×640 · перекрытие 20%"),
             ("03", "Поиск людей", "YOLO11s · склейка рамок"), ("04", "Итог", "Фото с рамками + CSV")]
    for index, (number, title, detail) in enumerate(steps):
        x = 0.75 + index * 3.15
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2), Inches(2.7), Inches(1.55))
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(255, 255, 255)
        card.line.color.rgb = RGBColor(226, 231, 237)
        add_text(slide, x + 0.2, 2.18, 0.6, 0.35, number, 14, (255, 92, 43), True)
        add_text(slide, x + 0.2, 2.58, 2.3, 0.42, title, 18, (17, 31, 54), True)
        add_text(slide, x + 0.2, 3.08, 2.3, 0.32, detail, 12, (91, 106, 123))
        if index < 3:
            add_text(slide, x + 2.75, 2.55, 0.35, 0.4, "→", 24, (255, 92, 43), True)
    add_bullets(slide, 1, 4.35, 11.2, [
        "Большие фото делятся на небольшие части, чтобы человек не стал слишком мелким.",
        "На стыках убираются похожие рамки. Пустые фото остаются только в отчете.",
        "Для каждого найденного человека записываются центр рамки и уверенность."
    ], 17, 0.72)

    # EDA и измеренные метрики.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, (246, 248, 251))
    add_heading(slide, "Данные", "Какой набор удалось проверить", 3)
    add_text(slide, 0.85, 1.83, 1.05, 0.5, "310", 34, (255, 92, 43), True)
    add_text(slide, 2.05, 1.96, 3.6, 0.35, "кадров в доступном архиве SARD", 15)
    add_text(slide, 0.85, 2.55, 1.05, 0.48, "547", 30, (17, 31, 54), True)
    add_text(slide, 2.05, 2.65, 3.7, 0.35, "людей на разметке · 155 фото без людей", 14)
    add_text(slide, 0.85, 3.2, 1.05, 0.48, "100%", 30, (17, 31, 54), True)
    add_text(slide, 2.05, 3.32, 3.7, 0.55, "все рамки меньше 1% кадра\nмедианная площадь — 0.057%", 14)
    add_text(slide, 6.05, 2.0, 6.0, 2.15,
             "В задании нужен набор примерно на 1980 фото.\n\nВ найденном архиве только 310 кадров. Авторы приготовили его для проверки, поэтому на нем модель не обучали.",
             20, (17, 31, 54))
    add_text(slide, 0.85, 5.55, 11.7, 0.65,
             "Разметку привели к одному классу: человек. Все 547 рамок занимают меньше 1% кадра.",
             16, (91, 106, 123))

    # Отдельно показываем измеренные метрики исходной модели.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, (246, 248, 251))
    add_heading(slide, "Первая проверка", "Без обучения модель часто пропускает людей", 4)
    slide.shapes.add_picture(str(chart), Inches(2.6), Inches(1.75), width=Inches(8.1))
    add_text(slide, 1.0, 5.15, 11.2, 0.65,
             "Точность — 0.486 · полнота — 0.251 · mAP50 — 0.276 · mAP50-95 — 0.089", 19, (17, 31, 54), True)
    add_text(slide, 1.0, 6.05, 11.2, 0.65,
             "Проверяли обычную YOLO11s без обучения на SARD. Эти цифры нужны только для сравнения после обучения.",
             15, (91, 106, 123))

    # Демонстрация и следующий шаг.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, (246, 248, 251))
    add_heading(slide, "Проверка программы", "Программа обработала все 310 снимков", 5)
    example = OUT / "output_images" / "beaches_110.jpg"
    slide.shapes.add_picture(str(example), Inches(0.75), Inches(1.82), width=Inches(7.15))
    add_text(slide, 8.25, 1.95, 4.2, 0.42, "Что получилось", 20, (17, 31, 54), True)
    add_bullets(slide, 8.28, 2.55, 4.25, [
        "155 снимков получили рамки модели.",
        "В среднем — 415 мс на снимок.",
        "Пустые снимки не сохранены."
    ], 15, 0.85)
    add_text(slide, 8.25, 5.42, 4.25, 0.42, "Пример результата", 18, (255, 92, 43), True)
    add_text(slide, 8.25, 5.9, 4.25, 0.9,
             "На снимке слева модель отметила человека рамкой. Это пример работы общей модели, не итог обучения на SARD.",
             13)
    add_text(slide, 0.8, 7.13, 11.8, 0.2, "Результаты получены с порогом уверенности 0.5 и тайлами 640×640.", 9, (91, 106, 123))

    # Что осталось сделать.
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide, (246, 248, 251))
    add_heading(slide, "Что дальше", "Что нужно для завершения работы", 6)
    add_bullets(slide, 0.95, 1.95, 11.3, [
        "Получить около 1980 фото с разметкой и контрольные снимки из задания.",
        "Проверить разметку и разделить данные на обучение, проверку и тест.",
        "Обучить YOLO11s и сохранить best.pt и best.onnx.",
        "Проверить модель на отложенных снимках и записать метрики.",
        "Обновить отчет, примеры ошибок и презентацию."
    ], 18, 0.83)
    add_text(slide, 0.95, 6.45, 11.2, 0.55,
             "Пока нет нужного набора, обученные веса и итоговые метрики получить нельзя.", 17, (17, 31, 54), True)

    output = OUT / "presentation.pptx"
    prs.save(output)
    print(output)


if __name__ == "__main__":
    main()
