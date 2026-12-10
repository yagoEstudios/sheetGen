"""
sheetgen - Extrae la partitura de un video (YouTube o archivo local) y la une en un PDF.

Pasos:
  1. Descarga el video con yt-dlp (si se pasa una URL).
  2. Detecta la region de la partitura: un rectangulo blanco mas o menos fijo.
  3. Recorre el video y guarda un recorte cada vez que el contenido de esa region cambia.
  4. Une los recortes en un PDF (varios por pagina A4).

Uso:
  python sheetgen.py                      (sin argumentos: abre la interfaz grafica)
  python sheetgen.py "https://www.youtube.com/watch?v=..." -o salida
  python sheetgen.py video.mp4 --region 0,480,1280,240
"""

from __future__ import annotations

import argparse
import contextlib
import os
import queue
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ----------------------------------------------------------------------------
# 1. Descarga
# ----------------------------------------------------------------------------

def download(url: str, outdir: Path, max_height: int) -> Path:
    import yt_dlp

    outdir.mkdir(parents=True, exist_ok=True)
    # Solo video (no hace falta audio) -> no necesita ffmpeg para unir pistas.
    # Se prefiere H.264 (avc1) porque OpenCV lo decodifica sin problemas.
    fmt = (
        f"bv*[vcodec^=avc1][height<={max_height}]/"
        f"bv*[ext=mp4][height<={max_height}]/"
        f"b[ext=mp4][height<={max_height}]/bv*/b"
    )
    # Nombre unico por descarga: video_ddmmaa_hhmmss (p. ej. video_101226_153012)
    base = "video_" + datetime.now().strftime("%d%m%y_%H%M%S")
    opts = {
        "format": fmt,
        "outtmpl": str(outdir / f"{base}.%(ext)s"),
        "noplaylist": True,
        "quiet": False,
        "noprogress": False,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.exists():
        # por si la extension final es distinta
        candidates = sorted(outdir.glob(f"{base}.*"))
        if not candidates:
            raise RuntimeError("No se encontro el video descargado")
        path = candidates[0]
    return path


# ----------------------------------------------------------------------------
# 2. Deteccion de la region de la partitura
# ----------------------------------------------------------------------------

@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int

    def iou(self, o: "Box") -> float:
        x1, y1 = max(self.x, o.x), max(self.y, o.y)
        x2 = min(self.x + self.w, o.x + o.w)
        y2 = min(self.y + self.h, o.y + o.h)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = self.w * self.h + o.w * o.h - inter
        return inter / union if union else 0.0

    def __str__(self) -> str:
        return f"{self.x},{self.y},{self.w},{self.h}"


def white_box_in_frame(frame: np.ndarray, min_area_frac: float) -> Box | None:
    """Busca el mayor rectangulo blanco (fondo de partitura) en un fotograma."""
    h, w = frame.shape[:2]
    cmin = frame.min(axis=2)
    cmax = frame.max(axis=2)
    white = ((cmin > 185) & ((cmax.astype(np.int16) - cmin) < 45)).astype(np.uint8) * 255

    # Cerrar huecos: notas, pentagramas y texto dentro del fondo blanco.
    k = max(9, h // 30)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < min_area_frac * w * h:
            continue
        fill = cv2.contourArea(c) / area  # que tan "rectangular" es
        if fill < 0.75:
            continue
        if area > best_area:
            best, best_area = Box(x, y, bw, bh), area
    return best


def detect_region(video: Path, samples: int, start: float, end: float | None,
                  min_area_frac: float = 0.04) -> Box:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(start * fps)
    f1 = min(n - 1, int(end * fps)) if end else n - 1
    boxes: list[Box] = []
    for idx in np.linspace(f0, f1, samples + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        b = white_box_in_frame(frame, min_area_frac)
        if b:
            boxes.append(b)
    cap.release()

    if not boxes:
        raise RuntimeError(
            "No se encontro ningun rectangulo blanco. Usa --region x,y,ancho,alto "
            "(puedes mirar un fotograma con --preview-only)."
        )

    # Elegir el rectangulo que mas fotogramas comparten (consenso por IoU).
    support = [[o for o in boxes if b.iou(o) > 0.8] for b in boxes]
    best_group = max(support, key=lambda g: (len(g), np.median([o.w * o.h for o in g])))
    med = np.median([[o.x, o.y, o.w, o.h] for o in best_group], axis=0).astype(int)
    m = 3  # meter un poco el borde para no arrastrar el marco del rectangulo
    box = Box(int(med[0]) + m, int(med[1]) + m, int(med[2]) - 2 * m, int(med[3]) - 2 * m)
    print(f"Region detectada: {box}  (presente en {len(best_group)}/{samples} muestras)")
    return box


def save_preview(video: Path, box: Box | None, out: Path, at: float) -> None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return
    if box:
        cv2.rectangle(frame, (box.x, box.y), (box.x + box.w, box.y + box.h), (0, 0, 255), 3)
    cv2.imwrite(str(out), frame)


# ----------------------------------------------------------------------------
# 3. Deteccion de cambios y recortes
# ----------------------------------------------------------------------------

WORK_WIDTH = 900  # ancho al que se reduce el recorte para comparar


def ink_mask(crop: np.ndarray) -> np.ndarray:
    """Mascara de 'tinta' (notas, pentagramas, texto) independiente de tintes claros."""
    h, w = crop.shape[:2]
    scale = WORK_WIDTH / w
    small = cv2.resize(crop, (WORK_WIDTH, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ink = (gray < 150).astype(np.uint8)
    # Quitar las lineas del pentagrama (iguales en todas las paginas) para que
    # la comparacion se centre en notas y texto.
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (WORK_WIDTH // 12, 1)))
    return (ink & ~lines.astype(bool)).astype(bool)


_DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def ink_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Fraccion de tinta que cambio entre a y b (tolerante a desplazamientos de 1-2 px)."""
    a8, b8 = a.astype(np.uint8), b.astype(np.uint8)
    da = cv2.dilate(a8, _DIL).astype(bool)
    db = cv2.dilate(b8, _DIL).astype(bool)
    changed = np.count_nonzero(a & ~db) + np.count_nonzero(b & ~da)
    denom = max(np.count_nonzero(a), np.count_nonzero(b), 1)
    return changed / (2 * denom) if denom else 0.0


def extract_pages(video: Path, box: Box, outdir: Path, interval: float, threshold: float,
                  stable_needed: int, no_repeats: bool, start: float, end: float | None,
                  min_ink: float = 0.003) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * interval))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    idx = int(start * fps)
    end_idx = int(end * fps) if end else total

    saved: list[Path] = []
    saved_inks: list[np.ndarray] = []
    buffer: list[np.ndarray] = []  # fotogramas de la pagina actual
    prev_ink = None
    stable = 0
    stable_tol = threshold * 0.6

    def flush() -> None:
        # La mediana de los fotogramas de la pagina borra cursores/resaltados que se mueven.
        if buffer and saved:
            img = np.median(np.stack(buffer), axis=0).astype(np.uint8) if len(buffer) >= 3 else buffer[0]
            cv2.imwrite(str(saved[-1]), img)
        buffer.clear()

    while idx < end_idx:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            crop = frame[box.y:box.y + box.h, box.x:box.x + box.w]
            ink = ink_mask(crop)

            # Esperar a que la imagen este quieta (evita capturar transiciones/fundidos).
            if prev_ink is not None and ink_diff(ink, prev_ink) < stable_tol:
                stable += 1
            else:
                stable = 0
            prev_ink = ink

            if stable >= stable_needed and ink.mean() > min_ink:
                refs = saved_inks if no_repeats else saved_inks[-1:]
                if all(ink_diff(ink, r) > threshold for r in refs):
                    flush()
                    t = idx / fps
                    p = outdir / f"page_{len(saved) + 1:03d}_{int(t // 60):02d}m{t % 60:04.1f}s.png"
                    saved.append(p)
                    saved_inks.append(ink)
                    buffer.append(crop.copy())
                    print(f"  [{t:7.1f}s] recorte {len(saved)} -> {p.name}")
                elif buffer and ink_diff(ink, saved_inks[-1]) < threshold:
                    buffer.append(crop.copy())
                    if len(buffer) > 40:
                        del buffer[::2]  # limitar memoria, manteniendo muestras repartidas
        idx += 1
        if idx % (step * 200) == 0 and total:
            print(f"  ... {100 * idx / total:.0f}%", flush=True)
    flush()
    cap.release()
    return saved


# ----------------------------------------------------------------------------
# 4. PDF
# ----------------------------------------------------------------------------

def build_pdf(images: list[Path], out: Path, one_per_page: bool, dpi: int = 200) -> None:
    page_w, page_h = int(8.27 * dpi), int(11.69 * dpi)  # A4
    margin, gap = int(0.4 * dpi), int(0.15 * dpi)
    content_w = page_w - 2 * margin
    pages: list[Image.Image] = []

    def new_page() -> Image.Image:
        return Image.new("RGB", (page_w, page_h), "white")

    page, y = new_page(), margin
    for p in images:
        im = Image.open(p).convert("RGB")
        scale = content_w / im.width
        nh = int(im.height * scale)
        if nh > page_h - 2 * margin:  # recorte muy alto: ajustarlo a la altura
            scale = (page_h - 2 * margin) / im.height
            nh = page_h - 2 * margin
        im = im.resize((int(im.width * scale), nh), Image.LANCZOS)

        if one_per_page or y + nh > page_h - margin:
            if y > margin:
                pages.append(page)
                page, y = new_page(), margin
        page.paste(im, ((page_w - im.width) // 2, y))
        y += nh + gap
    if y > margin:
        pages.append(page)

    if not pages:
        raise RuntimeError("No hay recortes para el PDF")
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=dpi)
    print(f"PDF: {out}  ({len(pages)} paginas, {len(images)} recortes)")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def parse_region(s: str) -> Box:
    parts = [int(v) for v in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("formato: x,y,ancho,alto")
    return Box(*parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extrae la partitura de un video a PDF.")
    ap.add_argument("source", help="URL de YouTube o ruta a un video local")
    ap.add_argument("-o", "--out", default="output", help="carpeta de salida (por defecto: output)")
    ap.add_argument("--region", type=parse_region, help="forzar region x,y,ancho,alto en pixeles")
    ap.add_argument("--interval", type=float, default=0.5, help="segundos entre muestras (0.5)")
    ap.add_argument("--threshold", type=float, default=0.2,
                    help="fraccion de tinta que debe cambiar para un recorte nuevo (0.2)")
    ap.add_argument("--stable", type=int, default=1,
                    help="muestras quietas necesarias antes de capturar (1)")
    ap.add_argument("--no-repeats", action="store_true",
                    help="no repetir paginas ya capturadas antes (no solo la anterior)")
    ap.add_argument("--start", type=float, default=0.0, help="ignorar los primeros N segundos")
    ap.add_argument("--end", type=float, default=None, help="parar en el segundo N")
    ap.add_argument("--one-per-page", action="store_true", help="un recorte por pagina del PDF")
    ap.add_argument("--max-height", type=int, default=1080, help="resolucion maxima a descargar")
    ap.add_argument("--preview-only", action="store_true",
                    help="solo detectar la region y guardar preview.jpg")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src = args.source
    if src.startswith(("http://", "https://")):
        print("Descargando video...")
        video = download(src, out / "video", args.max_height)
    else:
        video = Path(src)
        if not video.exists():
            print(f"No existe: {video}", file=sys.stderr)
            return 1

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"OpenCV no puede abrir {video}", file=sys.stderr)
        return 1
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    print(f"Video: {video}  {fw}x{fh}, {dur:.0f}s")

    box = args.region or detect_region(video, samples=40, start=args.start, end=args.end)
    mid = args.start + ((args.end or dur) - args.start) / 2
    save_preview(video, box, out / "preview.jpg", mid)
    print(f"Preview con la region marcada: {out / 'preview.jpg'}")
    if args.preview_only:
        return 0

    print("Buscando cambios en la partitura...")
    pages = extract_pages(video, box, out / "crops", args.interval, args.threshold,
                          args.stable, args.no_repeats, args.start, args.end)
    if not pages:
        print("No se capturo ningun recorte. Revisa preview.jpg o ajusta --region/--threshold.")
        return 1

    build_pdf(pages, out / f"{pdf_name(video)}.pdf", args.one_per_page)
    return 0


def pdf_name(video: Path) -> str:
    """video_101226_153012 -> partitura_101226_153012; un video local conserva su nombre."""
    if video.stem.startswith("video_"):
        return "partitura_" + video.stem[len("video_"):]
    return video.stem


# ----------------------------------------------------------------------------
# Interfaz grafica (customtkinter)
# ----------------------------------------------------------------------------

PREVIEW_W = 760


class QueueWriter:
    """Redirige los print() del hilo de trabajo al cuadro de registro."""

    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, s: str) -> None:
        if s.strip():
            self.q.put(("log", s.replace("\r", "\n").strip()))

    def flush(self) -> None:
        pass


def open_file(path: Path) -> None:
    import subprocess
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def make_app():
    # Importes aqui para que el modo terminal no necesite customtkinter.
    import tkinter as tk
    from tkinter import filedialog

    import customtkinter as ctk
    from PIL import ImageTk

    class App(ctk.CTk):
        def __init__(self) -> None:
            super().__init__()
            self.title("sheetGen")
            self.geometry("820x860")
            self.q: queue.Queue = queue.Queue()
            self.video: Path | None = None
            self.scale = 1.0
            self.drag_start: tuple[float, float] | None = None
            self.drag_mode: str | None = None  # None, "new" o bordes ("l", "rt", ...)
            self.rect: list[float] | None = None  # zona en coordenadas de la vista previa
            self.photo = None

            pad = {"padx": 10, "pady": 5}

            # --- Entrada / salida
            top = ctk.CTkFrame(self)
            top.pack(fill="x", **pad)
            top.columnconfigure(1, weight=1)
            ctk.CTkLabel(top, text="URL o vídeo:").grid(row=0, column=0, sticky="w", **pad)
            self.src = ctk.CTkEntry(top, placeholder_text="https://www.youtube.com/watch?v=...")
            self.src.grid(row=0, column=1, sticky="ew", **pad)
            ctk.CTkButton(top, text="Archivo…", width=90, command=self.pick_file).grid(row=0, column=2, **pad)
            ctk.CTkLabel(top, text="Carpeta salida:").grid(row=1, column=0, sticky="w", **pad)
            self.out = ctk.CTkEntry(top)
            self.out.insert(0, str(Path.cwd() / "output"))
            self.out.grid(row=1, column=1, sticky="ew", **pad)
            ctk.CTkButton(top, text="Elegir…", width=90, command=self.pick_out).grid(row=1, column=2, **pad)

            self.btn_load = ctk.CTkButton(self, text="1. Cargar vídeo y detectar zona", command=self.load)
            self.btn_load.pack(fill="x", **pad)

            # --- Vista previa (arrastra para cambiar la zona)
            self.canvas = tk.Canvas(self, width=PREVIEW_W, height=int(PREVIEW_W * 9 / 16),
                                    bg="#222", highlightthickness=0, cursor="crosshair")
            self.canvas.pack(**pad)
            self.canvas.bind("<ButtonPress-1>", self.on_press)
            self.canvas.bind("<B1-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_release)
            self.canvas.bind("<Motion>", self.on_motion)
            ctk.CTkLabel(self, text="Arrastra un borde o esquina para ajustar la zona, o dibuja una nueva",
                         text_color="gray").pack()

            # --- Opciones
            opts = ctk.CTkFrame(self)
            opts.pack(fill="x", **pad)
            ctk.CTkLabel(opts, text="Zona x,y,w,h:").grid(row=0, column=0, **pad)
            self.region = ctk.CTkEntry(opts, width=160)
            self.region.grid(row=0, column=1, **pad)
            self.region.bind("<Return>", self.region_typed)
            ctk.CTkLabel(opts, text="Inicio (s):").grid(row=0, column=2, **pad)
            self.start = ctk.CTkEntry(opts, width=60)
            self.start.insert(0, "0")
            self.start.grid(row=0, column=3, **pad)
            ctk.CTkLabel(opts, text="Fin (s):").grid(row=0, column=4, **pad)
            self.end = ctk.CTkEntry(opts, width=60, placeholder_text="final")
            self.end.grid(row=0, column=5, **pad)

            self.thr_label = ctk.CTkLabel(opts, text="Umbral cambio: 0.20")
            self.thr_label.grid(row=1, column=0, **pad)
            self.thr = ctk.CTkSlider(opts, from_=0.05, to=0.6, number_of_steps=55,
                                     command=lambda v: self.thr_label.configure(text=f"Umbral cambio: {v:.2f}"))
            self.thr.set(0.2)
            self.thr.grid(row=1, column=1, columnspan=3, sticky="ew", **pad)
            self.no_rep = ctk.CTkCheckBox(opts, text="Sin repetidas")
            self.no_rep.grid(row=1, column=4, columnspan=2, **pad)

            self.btn_run = ctk.CTkButton(self, text="2. Generar PDF", command=self.run, state="disabled")
            self.btn_run.pack(fill="x", **pad)

            self.log = ctk.CTkTextbox(self, height=140)
            self.log.pack(fill="both", expand=True, **pad)

            self.after(100, self.poll)

        # ------------------------------------------------------------ helpers
        def pick_file(self) -> None:
            f = filedialog.askopenfilename(
                filetypes=[("Vídeo", "*.mp4 *.mkv *.webm *.mov *.avi"), ("Todo", "*.*")])
            if f:
                self.src.delete(0, "end")
                self.src.insert(0, f)

        def pick_out(self) -> None:
            d = filedialog.askdirectory()
            if d:
                self.out.delete(0, "end")
                self.out.insert(0, d)

        def write_log(self, s: str) -> None:
            self.log.insert("end", s + "\n")
            self.log.see("end")

        def busy(self, on: bool) -> None:
            self.btn_load.configure(state="disabled" if on else "normal")
            self.btn_run.configure(state="disabled" if on or not self.video else "normal")

        def floats(self) -> tuple[float, float | None]:
            start = float(self.start.get() or 0)
            end = float(self.end.get()) if self.end.get().strip() else None
            return start, end

        def in_thread(self, fn) -> None:
            def wrapper():
                try:
                    with contextlib.redirect_stdout(QueueWriter(self.q)):
                        fn()
                except Exception as e:  # mostrar cualquier error en el registro
                    self.q.put(("log", f"ERROR: {e}"))
                finally:
                    self.q.put(("done", None))
            self.busy(True)
            threading.Thread(target=wrapper, daemon=True).start()

        def poll(self) -> None:
            while not self.q.empty():
                kind, data = self.q.get()
                if kind == "log":
                    self.write_log(data)
                elif kind == "preview":
                    self.show_preview(*data)
                elif kind == "done":
                    self.busy(False)
            self.after(100, self.poll)

        # ------------------------------------------------------------ paso 1
        def load(self) -> None:
            src = self.src.get().strip()
            if not src:
                self.write_log("Pon una URL o elige un archivo.")
                return
            out = Path(self.out.get())
            start, end = self.floats()

            def work():
                if src.startswith(("http://", "https://")):
                    print("Descargando vídeo...")
                    video = download(src, out / "video", 1080)
                else:
                    video = Path(src)
                self.video = video
                box = detect_region(video, samples=40, start=start, end=end)
                cap = cv2.VideoCapture(str(video))
                dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
                cap.set(cv2.CAP_PROP_POS_MSEC, (start + ((end or dur) - start) / 2) * 1000)
                ok, frame = cap.read()
                cap.release()
                if ok:
                    self.q.put(("preview", (frame, box)))
                print("Listo. Revisa la zona y pulsa 'Generar PDF'.")

            self.in_thread(work)

        def show_preview(self, frame, box: Box) -> None:
            h, w = frame.shape[:2]
            self.scale = PREVIEW_W / w
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = img.resize((PREVIEW_W, int(h * self.scale)))
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.configure(height=img.height)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
            self.set_region(box)

        def set_region(self, box: Box) -> None:
            self.region.delete(0, "end")
            self.region.insert(0, str(box))
            s = self.scale
            self.rect = [box.x * s, box.y * s, (box.x + box.w) * s, (box.y + box.h) * s]
            self.draw_rect()

        def region_typed(self, _e=None) -> None:
            if self.photo:
                try:
                    self.set_region(parse_region(self.region.get()))
                except Exception:
                    self.write_log("Zona no válida: usa x,y,ancho,alto")

        def draw_rect(self) -> None:
            self.canvas.delete("rect")
            if self.rect:
                self.canvas.create_rectangle(*self.rect, outline="red", width=2, tags="rect")

        # --------------------------------------------- arrastrar la zona
        # Cerca de un borde o esquina del rectangulo: se redimensiona.
        # En cualquier otro sitio: se dibuja una zona nueva.
        EDGE_TOL = 8
        CURSORS = {"l": "sb_h_double_arrow", "r": "sb_h_double_arrow",
                   "t": "sb_v_double_arrow", "b": "sb_v_double_arrow",
                   "lt": "size_nw_se", "rb": "size_nw_se",
                   "rt": "size_ne_sw", "lb": "size_ne_sw"}

        def hit_edges(self, x: float, y: float) -> str:
            if not self.rect:
                return ""
            x0, y0, x1, y1 = self.rect
            t = self.EDGE_TOL
            in_y = y0 - t <= y <= y1 + t
            in_x = x0 - t <= x <= x1 + t
            edges = ""
            if in_y and abs(x - x0) <= t:
                edges += "l"
            elif in_y and abs(x - x1) <= t:
                edges += "r"
            if in_x and abs(y - y0) <= t:
                edges += "t"
            elif in_x and abs(y - y1) <= t:
                edges += "b"
            return edges

        def on_motion(self, e) -> None:
            if self.drag_mode is None:
                self.canvas.configure(cursor=self.CURSORS.get(self.hit_edges(e.x, e.y), "crosshair"))

        def clamp(self, x: float, y: float) -> tuple[float, float]:
            w = self.photo.width() - 1
            h = self.photo.height() - 1
            return min(max(x, 0), w), min(max(y, 0), h)

        def on_press(self, e) -> None:
            if not self.photo:
                return
            edges = self.hit_edges(e.x, e.y)
            if edges:
                self.drag_mode = edges
            else:
                self.drag_mode = "new"
                self.drag_start = self.clamp(e.x, e.y)

        def on_drag(self, e) -> None:
            if self.drag_mode is None:
                return
            x, y = self.clamp(e.x, e.y)
            if self.drag_mode == "new":
                self.rect = [*self.drag_start, x, y]
            else:
                if "l" in self.drag_mode:
                    self.rect[0] = x
                if "r" in self.drag_mode:
                    self.rect[2] = x
                if "t" in self.drag_mode:
                    self.rect[1] = y
                if "b" in self.drag_mode:
                    self.rect[3] = y
            self.draw_rect()

        def on_release(self, e) -> None:
            if self.drag_mode is None:
                return
            self.drag_mode = None
            x0, y0, x1, y1 = self.rect
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            s = self.scale
            if x1 - x0 > 10 and y1 - y0 > 10:
                self.set_region(Box(round(x0 / s), round(y0 / s), round((x1 - x0) / s), round((y1 - y0) / s)))
            else:  # demasiado pequeno: volver a la zona anterior
                self.region_typed()

        # ------------------------------------------------------------ paso 2
        def run(self) -> None:
            try:
                box = parse_region(self.region.get())
                start, end = self.floats()
            except Exception:
                self.write_log("Zona o tiempos no válidos.")
                return
            out = Path(self.out.get())
            video, thr, no_rep = self.video, self.thr.get(), bool(self.no_rep.get())

            def work():
                print("Buscando cambios en la partitura...")
                crops = out / "crops"
                for old in crops.glob("page_*.png"):  # limpiar recortes de una ejecucion anterior
                    old.unlink()
                pages = extract_pages(video, box, crops, 0.5, thr, 1, no_rep, start, end)
                if not pages:
                    print("No se capturó nada. Prueba a ajustar la zona o el umbral.")
                    return
                pdf = out / f"{pdf_name(video)}.pdf"
                build_pdf(pages, pdf, one_per_page=False)
                open_file(pdf)

            self.in_thread(work)

    return App()


def run_gui() -> None:
    import customtkinter as ctk
    ctk.set_appearance_mode("dark")
    make_app().mainloop()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_gui()
    else:
        sys.exit(main())
