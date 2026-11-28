from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ai_plane_brightener.brighten import BrightenSettings
from ai_plane_brightener.cli import collect_images, process_image

DEFAULT_MODEL_PATH = (
    Path.cwd() / "yolov8s-seg.onnx"
    if (Path.cwd() / "yolov8s-seg.onnx").exists()
    else Path.cwd() / "yolov8n-seg.onnx"
)


class PlaneBrightenerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("AI Plane Brightener")
        self.geometry("720x520")
        self.minsize(680, 480)

        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar(value=str(Path.cwd() / "output"))
        self.model_path = tk.StringVar(value=str(DEFAULT_MODEL_PATH))
        self.confidence = tk.DoubleVar(value=0.25)
        self.class_id = tk.StringVar(value="4")
        self.mask_threshold = tk.DoubleVar(value=0.32)
        self.silhouette_grow = tk.DoubleVar(value=0.35)
        self.strength = tk.DoubleVar(value=1.0)
        self.shadow_lift = tk.DoubleVar(value=0.45)
        self.save_mask = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="选择照片或文件夹后开始处理。")
        self.messages: queue.Queue[str] = queue.Queue()

        self._build_ui()
        self.after(150, self._poll_messages)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=16)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(11, weight=1)

        ttk.Label(root, text="输入").grid(row=0, column=0, sticky="w", pady=6)
        ttk.Entry(root, textvariable=self.input_path).grid(row=0, column=1, sticky="ew", padx=8)
        input_buttons = ttk.Frame(root)
        input_buttons.grid(row=0, column=2, sticky="e")
        ttk.Button(input_buttons, text="照片", command=self._choose_file).pack(side="left", padx=(0, 4))
        ttk.Button(input_buttons, text="文件夹", command=self._choose_folder).pack(side="left")

        ttk.Label(root, text="输出").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Entry(root, textvariable=self.output_path).grid(row=1, column=1, sticky="ew", padx=8)
        ttk.Button(root, text="选择", command=self._choose_output).grid(row=1, column=2, sticky="e")

        ttk.Label(root, text="模型").grid(row=2, column=0, sticky="w", pady=6)
        ttk.Entry(root, textvariable=self.model_path).grid(row=2, column=1, sticky="ew", padx=8)
        ttk.Button(root, text="选择", command=self._choose_model).grid(row=2, column=2, sticky="e")

        self._add_slider(root, "检测置信度", self.confidence, 3, 0.05, 0.8)
        ttk.Label(root, text="类别 ID").grid(row=4, column=0, sticky="w", pady=6)
        ttk.Entry(root, textvariable=self.class_id).grid(row=4, column=1, sticky="ew", padx=8)
        ttk.Label(root, text="COCO=4，专用模型填 auto").grid(row=4, column=2, sticky="e")
        self._add_slider(root, "分割阈值", self.mask_threshold, 5, 0.15, 0.65)
        self._add_slider(root, "暗部轮廓补全", self.silhouette_grow, 6, 0.0, 1.0)
        self._add_slider(root, "增亮强度", self.strength, 7, 0.2, 1.8)
        self._add_slider(root, "暗部提升", self.shadow_lift, 8, 0.0, 1.0)

        ttk.Checkbutton(root, text="保存蒙版用于检查识别范围", variable=self.save_mask).grid(
            row=9, column=1, sticky="w", pady=8
        )

        action_bar = ttk.Frame(root)
        action_bar.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(8, 10))
        action_bar.columnconfigure(0, weight=1)
        ttk.Label(action_bar, textvariable=self.status).grid(row=0, column=0, sticky="w")
        self.start_button = ttk.Button(action_bar, text="开始处理", command=self._start)
        self.start_button.grid(row=0, column=1, sticky="e")

        self.log = tk.Text(root, height=12, wrap="word")
        self.log.grid(row=11, column=0, columnspan=3, sticky="nsew")

    def _add_slider(
        self,
        root: ttk.Frame,
        label: str,
        variable: tk.DoubleVar,
        row: int,
        from_: float,
        to: float,
    ) -> None:
        ttk.Label(root, text=label).grid(row=row, column=0, sticky="w", pady=6)
        slider = ttk.Scale(root, variable=variable, from_=from_, to=to, orient="horizontal")
        slider.grid(row=row, column=1, sticky="ew", padx=8)
        value = ttk.Label(root, textvariable=variable, width=8)
        value.grid(row=row, column=2, sticky="e")

    def _choose_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择照片",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.input_path.set(path)

    def _choose_folder(self) -> None:
        path = filedialog.askdirectory(title="选择照片文件夹")
        if path:
            self.input_path.set(path)

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(title="选择输出文件夹")
        if path:
            self.output_path.set(path)

    def _choose_model(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 YOLO ONNX 模型",
            filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")],
        )
        if path:
            self.model_path.set(path)

    def _start(self) -> None:
        input_path = Path(self.input_path.get())
        output_path = Path(self.output_path.get())
        model_path = Path(self.model_path.get())

        if not input_path.exists():
            messagebox.showerror("输入不存在", "请选择有效的照片或文件夹。")
            return
        if not model_path.exists():
            messagebox.showerror("模型不存在", "请先准备 YOLO 分割 ONNX 模型，例如 yolov8n-seg.onnx。")
            return

        self.start_button.configure(state="disabled")
        self.log.delete("1.0", "end")
        self.status.set("处理中...")

        worker = threading.Thread(
            target=self._run_batch,
            args=(input_path, output_path, model_path),
            daemon=True,
        )
        worker.start()

    def _run_batch(self, input_path: Path, output_path: Path, model_path: Path) -> None:
        paths = collect_images(input_path)
        if not paths:
            self.messages.put("没有找到可处理的图片。")
            self.messages.put("__DONE__")
            return

        settings = BrightenSettings(
            strength=float(self.strength.get()),
            shadow_lift=float(self.shadow_lift.get()),
        )
        output_path.mkdir(parents=True, exist_ok=True)

        failures = 0
        for index, path in enumerate(paths, start=1):
            try:
                result = process_image(
                    path=path,
                    output_dir=output_path,
                    model_path=model_path,
                    confidence=float(self.confidence.get()),
                    class_id=self._parse_class_id(),
                    iou=0.45,
                    mask_threshold=float(self.mask_threshold.get()),
                    refine_crop=True,
                    silhouette_grow=float(self.silhouette_grow.get()),
                    settings=settings,
                    save_mask=bool(self.save_mask.get()),
                    save_proof=bool(self.save_mask.get()),
                    require_segmentation=True,
                    strict_mask_quality=True,
                )
                self.messages.put(
                    f"[{index}/{len(paths)}] OK  {path.name} -> {result.output_path.name} "
                    f"蒙版 {result.mask_coverage * 100:.1f}% / 目标 {result.mask_target * 100:.1f}%"
                )
            except Exception as exc:
                failures += 1
                self.messages.put(f"[{index}/{len(paths)}] ERR {path.name}: {exc}")

        self.messages.put(f"完成。成功 {len(paths) - failures} 张，失败 {failures} 张。")
        self.messages.put("__DONE__")

    def _poll_messages(self) -> None:
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                break

            if message == "__DONE__":
                self.status.set("处理完成。")
                self.start_button.configure(state="normal")
            else:
                self.log.insert("end", message + "\n")
                self.log.see("end")

        self.after(150, self._poll_messages)

    def _parse_class_id(self) -> int | None:
        value = self.class_id.get().strip().lower()
        if value == "auto":
            return None
        return int(value)


if __name__ == "__main__":
    app = PlaneBrightenerApp()
    app.mainloop()
