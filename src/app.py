"""Оконная оболочка для запуска детектора из VS Code."""
from __future__ import annotations

import base64
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class DetectionApp:
    """Окно для выбора снимков, запуска детекции и просмотра результатов."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Поисковый отряд — поиск людей на снимках")
        self.root.geometry("1180x760")
        self.root.minsize(960, 640)

        self.input_dir = tk.StringVar()
        self.weights = tk.StringVar(value=str(ROOT / "weights" / "best.pt"))
        self.confidence = tk.StringVar(value="0.5")
        self.tile_size = tk.StringVar(value="640")
        self.overlap = tk.StringVar(value="0.2")
        self.output_dir = tk.StringVar(value=str(ROOT / "output_images"))
        self.report_path = tk.StringVar(value=str(ROOT / "report.csv"))
        self.device = tk.StringVar(value="Авто")
        self.intro_text = tk.StringVar(value="Выберите любое фото — программа обработает все снимки из той же папки.")
        self.status_text = tk.StringVar(value="Готово к запуску")

        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.worker: threading.Thread | None = None
        self.started_at = 0.0
        self.preview_image: tk.PhotoImage | None = None
        self.preview_array = None

        self._build_ui()
        self.root.after(100, self._read_events)

    def _build_ui(self) -> None:
        """Создаёт поля настройки, журнал и панель просмотра кадров."""
        style = ttk.Style()
        style.theme_use("clam")
        page, card, navy, ink, muted = "#F2F5F9", "#FFFFFF", "#172B45", "#24364B", "#66768A"
        accent = "#F0643D"
        self.root.configure(background=page)
        style.configure("TFrame", background=page)
        style.configure("Card.TFrame", background=card)
        style.configure("TLabel", background=page, foreground=ink, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=card, foreground=ink, font=("Segoe UI", 10))
        style.configure("Hint.TLabel", background=page, foreground=muted, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=navy, foreground="#FFFFFF", font=("Segoe UI", 22, "bold"))
        style.configure("HeaderHint.TLabel", background=navy, foreground="#D0DCE9", font=("Segoe UI", 10))
        style.configure("Status.TLabel", background=page, foreground=muted, font=("Segoe UI", 9, "bold"))
        style.configure("TLabelframe", background=card, bordercolor="#DCE4ED", relief="flat", borderwidth=1)
        style.configure("TLabelframe.Label", background=card, foreground=navy, font=("Segoe UI", 10, "bold"))
        style.configure("TEntry", fieldbackground="#FFFFFF", foreground=ink, padding=(7, 6), bordercolor="#CCD6E2")
        style.configure("TCombobox", fieldbackground="#FFFFFF", foreground=ink, padding=(6, 5), arrowcolor=navy)
        style.map("TCombobox", fieldbackground=[("readonly", "#FFFFFF")], foreground=[("readonly", ink)])
        style.configure("TButton", background="#E8EDF3", foreground=navy, padding=(10, 7), font=("Segoe UI", 9, "bold"), borderwidth=0)
        style.map("TButton", background=[("active", "#DCE5EF"), ("disabled", "#E8EDF3")])
        style.configure("Run.TButton", background=accent, foreground="#FFFFFF", padding=(14, 9), font=("Segoe UI", 10, "bold"))
        style.map("Run.TButton", background=[("active", "#D94F2C"), ("disabled", "#E8A08A")], foreground=[("disabled", "#FFFFFF")])
        style.configure("Horizontal.TProgressbar", troughcolor="#DCE4ED", background=accent, bordercolor="#DCE4ED", lightcolor=accent, darkcolor=accent, thickness=7)

        outer = tk.Frame(self.root, bg=page, padx=18, pady=18)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)

        header = tk.Frame(outer, bg=navy, padx=18, pady=15)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        tk.Frame(header, bg=accent, width=5).pack(side="left", fill="y", padx=(0, 14))
        title_block = tk.Frame(header, bg=navy)
        title_block.pack(side="left", fill="x", expand=True)
        ttk.Label(title_block, text="Поисковый отряд", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_block, text="Поиск людей на снимках с беспилотника", style="HeaderHint.TLabel").pack(anchor="w", pady=(3, 0))
        ttk.Label(header, text="YOLO11s", style="HeaderHint.TLabel").pack(side="right", padx=8)
        ttk.Label(outer, textvariable=self.intro_text, style="Hint.TLabel").grid(row=1, column=0, sticky="w", pady=(0, 9))

        settings = ttk.LabelFrame(outer, text="  ПАРАМЕТРЫ ОБРАБОТКИ  ", padding=12)
        settings.grid(row=2, column=0, sticky="ew")
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)
        self._path_row(settings, 0, "Папка со снимками", self.input_dir, self._choose_input, "Выбрать фото…")
        self._path_row(settings, 1, "Веса модели", self.weights, self._choose_weights)
        self._path_row(settings, 2, "Папка с результатом", self.output_dir, self._choose_output)
        self._path_row(settings, 3, "CSV-отчёт", self.report_path, self._choose_report)

        ttk.Label(settings, text="Уверенность", style="Card.TLabel").grid(row=4, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(settings, textvariable=self.confidence, width=12).grid(row=4, column=1, sticky="w", pady=(10, 0))
        ttk.Label(settings, text="Размер тайла", style="Card.TLabel").grid(row=4, column=2, sticky="w", padx=(16, 0), pady=(10, 0))
        ttk.Entry(settings, textvariable=self.tile_size, width=12).grid(row=4, column=3, sticky="w", pady=(10, 0))
        ttk.Label(settings, text="Перекрытие", style="Card.TLabel").grid(row=5, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(settings, textvariable=self.overlap, width=12).grid(row=5, column=1, sticky="w", pady=(8, 0))
        ttk.Label(settings, text="Устройство", style="Card.TLabel").grid(row=5, column=2, sticky="w", padx=(16, 0), pady=(8, 0))
        ttk.Combobox(
            settings, textvariable=self.device, values=("Авто", "GPU 0", "CPU"),
            state="readonly", width=10,
        ).grid(row=5, column=3, sticky="w", pady=(8, 0))

        actions = ttk.Frame(outer)
        actions.grid(row=3, column=0, sticky="ew", pady=(10, 8))
        actions.columnconfigure(0, weight=1)
        self.run_button = ttk.Button(actions, text="Запустить поиск", style="Run.TButton", command=self._start)
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(actions, text="Остановить", command=self._cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=(8, 0))
        ttk.Label(actions, textvariable=self.status_text, style="Status.TLabel").pack(side="left", padx=(14, 0))
        ttk.Button(actions, text="Открыть папку с результатом", command=self._open_output).pack(side="right")
        ttk.Button(actions, text="Открыть CSV", command=self._open_report).pack(side="right", padx=(0, 8))

        self.progress = ttk.Progressbar(outer, mode="determinate", maximum=100)
        self.progress.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        self.progress.grid_remove()

        body = ttk.Panedwindow(outer, orient="horizontal")
        body.grid(row=5, column=0, sticky="nsew")
        outer.rowconfigure(5, weight=1)
        log_frame = ttk.LabelFrame(body, text="  ЖУРНАЛ  ", padding=10)
        preview_frame = ttk.LabelFrame(body, text="  НАЙДЕННЫЕ ЛЮДИ  ", padding=10)
        body.add(log_frame, weight=3)
        body.add(preview_frame, weight=2)

        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log = tk.Text(log_frame, height=12, wrap="word", state="disabled", font=("Cascadia Code", 9),
                           bg="#111B2A", fg="#DCE7F5", insertbackground="#FFFFFF", relief="flat",
                           padx=10, pady=9, highlightthickness=0)
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        preview_frame.rowconfigure(2, weight=1)
        preview_frame.columnconfigure(0, weight=1)
        ttk.Label(preview_frame, text="Выберите кадр для просмотра", style="Card.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.selected_image = tk.StringVar()
        self.image_picker = ttk.Combobox(preview_frame, textvariable=self.selected_image, state="readonly")
        self.image_picker.grid(row=1, column=0, sticky="ew")
        self.image_picker.bind("<<ComboboxSelected>>", self._show_selected_image)
        self.preview = tk.Label(preview_frame, text="После запуска здесь появятся\nснимки с найденными людьми.",
                                anchor="center", justify="center", bg="#EAF0F6", fg=muted,
                                font=("Segoe UI", 10), padx=8, pady=8)
        self.preview.grid(row=2, column=0, sticky="nsew", pady=(8, 0))
        self.preview.bind("<Configure>", self._resize_preview)

    @staticmethod
    def _path_row(parent: ttk.LabelFrame, row: int, title: str, variable: tk.StringVar, command,
                  button_text: str = "Обзор…") -> None:
        ttk.Label(parent, text=title, style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, columnspan=3, sticky="ew", padx=(8, 8), pady=3)
        ttk.Button(parent, text=button_text, command=command).grid(row=row, column=4, sticky="e", pady=3)

    def _choose_input(self) -> None:
        """Выбирает видимое фото, затем обрабатывает все снимки из его папки."""
        initial_dir = self.input_dir.get() or str(ROOT / "SARD" / "images" / "test")
        path = filedialog.askopenfilename(
            title="Выберите любой снимок из нужной папки",
            initialdir=initial_dir,
            filetypes=(("Снимки", "*.jpg *.jpeg *.png"), ("Все файлы", "*.*")),
        )
        if path:
            folder = Path(path).parent
            self.input_dir.set(str(folder))
            count = sum(1 for item in folder.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)
            self.intro_text.set(f"Папка выбрана: {folder}  ·  снимков: {count}  ·  будут обработаны все снимки в папке")

    def _choose_weights(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите веса модели",
            initialdir=str(ROOT / "weights"),
            filetypes=(("Модели YOLO", "*.pt *.onnx"), ("Все файлы", "*.*")),
        )
        if path:
            self.weights.set(path)

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(title="Выберите папку для снимков с рамками")
        if path:
            self.output_dir.set(path)

    def _choose_report(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Куда сохранить CSV-отчёт", defaultextension=".csv",
            filetypes=(("CSV", "*.csv"),), initialfile="report.csv",
        )
        if path:
            self.report_path.set(path)

    def _start(self) -> None:
        """Проверяет настройки и запускает CLI в фоновом потоке."""
        input_path = Path(self.input_dir.get()).expanduser()
        weights_path = Path(self.weights.get()).expanduser()
        output_path = Path(self.output_dir.get()).expanduser()
        report_path = Path(self.report_path.get()).expanduser()
        if not input_path.is_dir():
            messagebox.showerror("Нет папки", "Выберите существующую папку со снимками.")
            return
        if not weights_path.is_file():
            messagebox.showerror("Нет весов", "Укажите файл модели .pt или .onnx. Сначала нужно обучить модель.")
            return
        if not any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in input_path.iterdir()):
            messagebox.showerror("Нет снимков", "В выбранной папке нет файлов JPG, JPEG или PNG.")
            return
        try:
            conf = float(self.confidence.get())
            overlap = float(self.overlap.get())
            tile_size = int(self.tile_size.get())
        except ValueError:
            messagebox.showerror("Проверьте настройки", "Уверенность и перекрытие должны быть числами, размер тайла — целым числом.")
            return
        if not 0 <= conf <= 1 or not 0 <= overlap < 1 or tile_size < 32:
            messagebox.showerror("Проверьте настройки", "Уверенность: от 0 до 1; перекрытие: от 0 до 1; тайл: не меньше 32.")
            return

        command = [
            sys.executable, "-u", str(ROOT / "src" / "detect.py"),
            "--input", str(input_path.resolve()), "--weights", str(weights_path.resolve()),
            "--conf", str(conf), "--tile-size", str(tile_size), "--overlap", str(overlap),
            "--output-dir", str(output_path.resolve()), "--report", str(report_path.resolve()),
        ]
        if self.device.get() == "CPU" or (self.device.get() == "Авто" and weights_path.suffix.lower() == ".onnx"):
            command.extend(("--device", "cpu"))
        elif self.device.get() == "GPU 0":
            command.extend(("--device", "0"))

        self.started_at = time.time()
        self.progress.configure(value=0)
        self.progress.grid()
        self.status_text.set("Обработка снимков…")
        self.image_picker.configure(values=())
        self.selected_image.set("")
        self.preview.configure(image="", text="Обработка…")
        self.preview_image = None
        image_count = sum(1 for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        self._write_log(f"\nПоиск запущен. Снимков в папке: {image_count}.\n")
        self.run_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.worker = threading.Thread(target=self._run_process, args=(command,), daemon=True)
        self.worker.start()

    def _run_process(self, command: list[str]) -> None:
        """Читает вывод детектора, не блокируя окно приложения."""
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            self.process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.events.put(("log", line))
                if line.startswith("[") and "/" in line:
                    try:
                        progress = line[1:line.index("]")]
                        done, total = (int(part) for part in progress.split("/", 1))
                        self.events.put(("progress", (done, total)))
                    except (ValueError, IndexError):
                        pass
            return_code = self.process.wait()
            self.events.put(("finished", return_code))
        except Exception as exc:  # Ошибку потока показываем в основном окне.
            self.events.put(("error", str(exc)))
        finally:
            self.process = None

    def _read_events(self) -> None:
        """Обновляет журнал, индикатор и список изображений из очереди."""
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self._write_log(str(value))
                elif kind == "progress":
                    done, total = value  # type: ignore[misc]
                    self.progress.configure(maximum=total, value=done)
                    self.status_text.set(f"Обработано {done} из {total}")
                elif kind == "finished":
                    self._finish(int(value))
                elif kind == "error":
                    self._write_log(f"\nОшибка запуска: {value}\n")
                    self._finish(1)
        except queue.Empty:
            pass
        self.root.after(100, self._read_events)

    def _finish(self, return_code: int) -> None:
        self.run_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        if return_code == 0:
            self._load_results()
            found = len(getattr(self, "current_images", []))
            self.progress.grid_remove()
            self.status_text.set(f"Готово · кадры с людьми: {found}")
            self._write_log(f"\nГотово. Кадры с людьми: {found}.\n")
        else:
            self.progress.grid_remove()
            self.status_text.set("Обработка прервана или завершилась с ошибкой")
            self._write_log(f"\nОбработка завершилась с кодом {return_code}. Проверьте журнал выше.\n")

    def _load_results(self) -> None:
        """Показывает кадры, созданные в текущем запуске."""
        folder = Path(self.output_dir.get()).expanduser()
        if not folder.is_dir():
            self.preview.configure(image="", text="Папка результатов не создана.")
            return
        images = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
             and p.stat().st_mtime >= self.started_at - 2),
            key=lambda p: p.name.lower(),
        )
        self.current_images = images
        if images:
            self.image_picker.configure(values=tuple(path.name for path in images))
            self.image_picker.current(0)
            self._show_selected_image()
        else:
            self.preview_array = None
            self.preview.configure(image="", text="На снимках этого запуска люди не найдены.")

    def _show_selected_image(self, _event=None) -> None:
        """Загружает выбранный результат в область предпросмотра."""
        index = self.image_picker.current()
        if index < 0 or index >= len(getattr(self, "current_images", [])):
            return
        image = cv2.imread(str(self.current_images[index]))
        if image is None:
            self.preview_array = None
            self.preview.configure(image="", text="Не удалось открыть изображение.")
            return
        self.preview_array = image
        self._render_preview()

    def _resize_preview(self, _event=None) -> None:
        """Повторно вписывает кадр, если пользователь изменил размер окна."""
        if self.preview_array is not None:
            self._render_preview()

    def _render_preview(self) -> None:
        """Уменьшает снимок до реального размера области предпросмотра."""
        if self.preview_array is None:
            return
        available_width = self.preview.winfo_width() - 20
        available_height = self.preview.winfo_height() - 20
        if available_width < 50 or available_height < 50:
            return
        height, width = self.preview_array.shape[:2]
        scale = min(1.0, available_width / width, available_height / height)
        if scale < 1.0:
            image = cv2.resize(self.preview_array, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
        else:
            image = self.preview_array
        success, png = cv2.imencode(".png", image)
        if not success:
            self.preview.configure(image="", text="Не удалось подготовить предпросмотр.")
            return
        encoded = base64.b64encode(png.tobytes()).decode("ascii")
        self.preview_image = tk.PhotoImage(data=encoded)
        self.preview.configure(image=self.preview_image, text="")

    def _cancel(self) -> None:
        """Останавливает запущенный процесс обработки."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.status_text.set("Останавливаю обработку…")
            self._write_log("\nОстановка запрошена…\n")

    def _write_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.configure(state="disabled")

    def _open_output(self) -> None:
        path = Path(self.output_dir.get()).expanduser()
        if not path.is_dir():
            messagebox.showinfo("Папка пока пуста", "Сначала запустите обработку снимков.")
            return
        self._open_path(path)

    def _open_report(self) -> None:
        path = Path(self.report_path.get()).expanduser()
        if not path.is_file():
            messagebox.showinfo("Отчёт не найден", "Сначала запустите обработку снимков.")
            return
        self._open_path(path)

    @staticmethod
    def _open_path(path: Path) -> None:
        """Открывает папку или CSV стандартной программой системы."""
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                import webbrowser
                webbrowser.open(path.resolve().as_uri())
        except OSError as exc:
            messagebox.showerror("Не удалось открыть", str(exc))


def main() -> None:
    """Запускает оконное приложение."""
    root = tk.Tk()
    DetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
