#!/usr/bin/env python3
"""
Visualiza etiquetas YOLO cuyo LADO MENOR (a la resolucion de entrenamiento)
cae dentro de un rango de pixeles, dibujadas sobre su imagen real.

  lado_menor_px = min(w_norm, h_norm) * NET_INPUT_SIZE

Sirve para decidir "a partir de que tamano ya no distingo enferma de sana":
pones un rango (ej. 0-10 px, o 12-14 px) y ves recortes de esas cajas con la
clase que dice su etiqueta. Asi comparas tu ojo contra la etiqueta.

Dos modos:
  - "montage"     : rejilla de recortes (PNGs en OUTDIR). Ideal para juzgar
                    muchas de un vistazo. Funciona sin pantalla (headless).
  - "interactive" : una caja por vez, imagen completa + zoom; navega con
                    flechas.  ->/espacio = siguiente   <- = anterior   q = salir
                    (necesita entorno grafico; si no hay, cae a "montage").

Uso: edita la CONFIGURACION y corre:
    python visualizar_rangos.py
"""

import os
import sys
import random
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

# =========================================================================== #
#                             CONFIGURACION                                    #
# =========================================================================== #

# ---- Rutas ----
DATASET_ROOT = "/home/air/Cocoa_Detection.v3i.yolov8"
NAMES_FILE   = None     # data.yaml con nombres; None -> autodetecta en DATASET_ROOT

# ---- Rango a visualizar (lado menor en px @ imgsz) ----
NET_INPUT_SIZE = 640    # DEBE coincidir con el imgsz de entrenamiento; define la
                        # escala del "lado menor px" (ver yolo_eda.py).
MIN_PX = 12.0            # limite inferior del rango, INCLUSIVE
MAX_PX = 16.0           # limite superior del rango, EXCLUSIVO  -> [MIN_PX, MAX_PX)

# ---- Filtros y muestreo ----
FILTER_CLASS = None     # None = todas las clases; o un id (ej. 0) para ver solo esa
SPLITS       = None     # None = autodetecta (subcarpetas con labels/, o labels/
                        # directa en la raiz); o una tupla, ej. ("train","valid")
MAX_SAMPLES  = 48       # cuantas cajas mostrar como maximo
SHUFFLE      = True     # True = muestra aleatoria; False = las primeras encontradas
RANDOM_SEED  = 0

# ---- Modo y estilo ----
MODE          = "interactive"   # "montage" o "interactive"
COLS          = 8           # columnas de la rejilla (montage)
ROWS_PER_PAGE = 6           # filas por pagina; COLS*ROWS_PER_PAGE = cajas por PNG
ZOOM_FACTOR   = 6           # contexto alrededor de la caja (x veces su lado mayor)
MIN_CROP_PX   = 48          # recorte minimo en px del original (para cajas diminutas)

# color por clase (borde y titulo), asignado por id: clase 0=rojo, 1=verde,
# 2=azul, ... (se repite ciclicamente si hay mas clases que colores)
PALETTE = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd",
           "#8c564b", "#e377c2", "#17becf"]

# ---- Salida ----
OUTDIR  = "yolo_eda_out"    # relativa -> junto a este script
FIG_DPI = 130

# =========================================================================== #
#                          FIN DE LA CONFIGURACION                             #
# =========================================================================== #

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def load_names(root, names_file):
    p = Path(names_file) if names_file else Path(root) / "data.yaml"
    if not p.exists():
        return {}
    try:
        import yaml
        data = yaml.safe_load(p.read_text())
        names = data.get("names")
        if isinstance(names, dict):
            return {int(k): v for k, v in names.items()}
        if isinstance(names, list):
            return {i: n for i, n in enumerate(names)}
    except Exception as e:
        print(f"[aviso] no se pudo leer {p} ({e}); se usan IDs numericos.")
    return {}


def cname(cid, names):
    return f"{names[cid]}" if cid in names else str(cid)


def color_for(cid):
    return PALETTE[cid % len(PALETTE)]


def build_stem_map(images_dir):
    """stem -> ruta de imagen, probando extensiones en minuscula y mayuscula."""
    m = {}
    if not images_dir or not images_dir.is_dir():
        return m
    for ext in IMG_EXTS:
        for img in list(images_dir.glob(f"*{ext}")) + list(images_dir.glob(f"*{ext.upper()}")):
            m.setdefault(img.stem, img)
    return m


def discover_splits(root):
    """Subcarpetas con labels/ (train/valid/test, val o nombres propios);
    si no hay ninguna, acepta root/labels directa (split '')."""
    order = {"train": 0, "valid": 1, "val": 1, "test": 2}
    subs = [d.name for d in sorted(root.iterdir(),
                                   key=lambda p: (order.get(p.name, 99), p.name))
            if d.is_dir() and (d / "labels").is_dir()]
    if subs:
        return subs
    if (root / "labels").is_dir():
        return [""]
    return []


def collect_boxes(root, names):
    """Recorre los splits y devuelve las cajas dentro del rango pedido."""
    boxes = []
    splits = SPLITS if SPLITS is not None else discover_splits(root)
    if not splits:
        sys.exit(f"[error] no hay subcarpetas con labels/ (ni labels/ directa) en {root}")
    for split in splits:
        labels_dir = root / split / "labels"
        images_dir = root / split / "images"
        if not labels_dir.is_dir():
            continue
        stem_map = build_stem_map(images_dir)
        for txt in sorted(labels_dir.glob("*.txt")):
            img_path = stem_map.get(txt.stem)
            if img_path is None:
                continue  # sin imagen no hay nada que visualizar
            for lineno, raw in enumerate(txt.read_text().splitlines(), start=1):
                s = raw.strip()
                if not s:
                    continue
                parts = s.split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    continue
                if w <= 0 or h <= 0:
                    continue
                if FILTER_CLASS is not None and cls != FILTER_CLASS:
                    continue
                min_side = min(w, h) * NET_INPUT_SIZE
                if not (MIN_PX <= min_side < MAX_PX):
                    continue
                boxes.append({"split": split, "file": txt.name, "line": lineno,
                              "cls": cls, "coords": (xc, yc, w, h),
                              "min_side_px": min_side, "img_path": img_path})
    return boxes


_img_cache = {}
def load_image(path):
    key = str(path)
    if key not in _img_cache:
        if len(_img_cache) > 24:      # cache pequeno para no llenar memoria
            _img_cache.clear()
        with Image.open(path) as im:
            _img_cache[key] = np.asarray(im.convert("RGB"))
    return _img_cache[key]


def crop_around(img, coords):
    """Recorta un cuadro con contexto alrededor de la caja. Devuelve el recorte
    y la caja en coordenadas del recorte (x, y, w, h en px)."""
    H, W = img.shape[:2]
    xc, yc, bw, bh = coords
    cx, cy = xc * W, yc * H
    bw_px, bh_px = bw * W, bh * H
    side = max(max(bw_px, bh_px) * ZOOM_FACTOR, MIN_CROP_PX)
    half = side / 2
    x1, x2 = int(max(0, cx - half)), int(min(W, cx + half))
    y1, y2 = int(max(0, cy - half)), int(min(H, cy + half))
    crop = img[y1:y2, x1:x2]
    box_xy = (cx - bw_px / 2 - x1, cy - bh_px / 2 - y1, bw_px, bh_px)
    return crop, box_xy


def rango_str():
    return f"{MIN_PX:.0f}-{MAX_PX:.0f}px"


def render_montage(boxes, names, outdir):
    per_page = COLS * ROWS_PER_PAGE
    n_pages = (len(boxes) + per_page - 1) // per_page
    paths = []
    for pg in range(n_pages):
        chunk = boxes[pg * per_page:(pg + 1) * per_page]
        rows = (len(chunk) + COLS - 1) // COLS
        fig, axes = plt.subplots(rows, COLS, figsize=(COLS * 2.0, rows * 2.3),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, b in zip(axes.ravel(), chunk):
            crop, (bx, by, bw, bh) = crop_around(load_image(b["img_path"]), b["coords"])
            col = color_for(b["cls"])
            ax.imshow(crop)
            ax.add_patch(Rectangle((bx, by), bw, bh, fill=False,
                                   edgecolor=col, linewidth=1.6))
            ax.set_title(f"{cname(b['cls'], names)} · {b['min_side_px']:.0f}px",
                         fontsize=8, color=col)
        pag = f" (pag {pg+1}/{n_pages})" if n_pages > 1 else ""
        fig.suptitle(f"Cajas con lado menor en {rango_str()} @ imgsz={NET_INPUT_SIZE}"
                     f"  —  {len(boxes)} en total{pag}", fontsize=12, y=1.005)
        fig.tight_layout()
        suf = f"_p{pg+1}" if n_pages > 1 else ""
        path = outdir / f"rango_{rango_str()}{suf}.png"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def render_interactive(boxes, names):
    state = {"i": 0}
    fig, (axf, axz) = plt.subplots(1, 2, figsize=(14, 7),
                                   gridspec_kw={"width_ratios": [1, 1]})

    def draw():
        b = boxes[state["i"]]
        img = load_image(b["img_path"])
        H, W = img.shape[:2]
        xc, yc, bw, bh = b["coords"]
        col = color_for(b["cls"])

        axf.clear(); axz.clear()
        axf.imshow(img); axf.axis("off")
        axf.add_patch(Rectangle(((xc - bw/2) * W, (yc - bh/2) * H), bw * W, bh * H,
                                fill=False, edgecolor=col, linewidth=1.8))
        axf.set_title(f"{b['split']}/{b['file']}  (imagen completa)", fontsize=9)

        crop, (bx, by, bw_px, bh_px) = crop_around(img, b["coords"])
        axz.imshow(crop); axz.axis("off")
        axz.add_patch(Rectangle((bx, by), bw_px, bh_px, fill=False,
                                edgecolor=col, linewidth=2.0))
        axz.set_title(f"zoom — {cname(b['cls'], names)} · "
                      f"lado menor {b['min_side_px']:.0f}px", fontsize=11, color=col)

        fig.suptitle(f"[{state['i']+1}/{len(boxes)}]  rango {rango_str()}   "
                     f"(->/espacio siguiente, <- anterior, q salir)", fontsize=11)
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key in ("right", " "):
            state["i"] = min(len(boxes) - 1, state["i"] + 1); draw()
        elif ev.key == "left":
            state["i"] = max(0, state["i"] - 1); draw()
        elif ev.key in ("q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()


def main():
    root = Path(DATASET_ROOT)
    if not root.is_dir():
        sys.exit(f"[error] no existe DATASET_ROOT: {root}")
    if not (MIN_PX < MAX_PX):
        sys.exit("[error] MIN_PX debe ser menor que MAX_PX.")
    names = load_names(root, NAMES_FILE)

    outdir = Path(OUTDIR)
    if not outdir.is_absolute():
        outdir = Path(__file__).resolve().parent / outdir

    boxes = collect_boxes(root, names)
    print(f"Cajas con lado menor en {rango_str()} @ imgsz={NET_INPUT_SIZE}: "
          f"{len(boxes)}")
    if FILTER_CLASS is not None:
        print(f"  (filtradas a la clase {cname(FILTER_CLASS, names)})")
    if not boxes:
        sys.exit("[info] no hay cajas en ese rango; ajusta MIN_PX/MAX_PX.")

    porclase = {}
    for b in boxes:
        porclase[b["cls"]] = porclase.get(b["cls"], 0) + 1
    print("  por clase: " + ", ".join(f"{cname(c, names)}: {n}"
                                      for c, n in sorted(porclase.items())))

    if SHUFFLE:
        random.seed(RANDOM_SEED)
        random.shuffle(boxes)
    if len(boxes) > MAX_SAMPLES:
        print(f"  mostrando una muestra de {MAX_SAMPLES} (sube MAX_SAMPLES para ver mas)")
        boxes = boxes[:MAX_SAMPLES]

    mode = MODE
    has_display = bool(os.environ.get("DISPLAY")) or sys.platform in ("darwin", "win32")
    if mode == "interactive" and not has_display:
        print("[aviso] sin entorno grafico (DISPLAY); usando modo 'montage'.")
        mode = "montage"

    if mode == "interactive":
        render_interactive(boxes, names)
    else:
        outdir.mkdir(parents=True, exist_ok=True)
        paths = render_montage(boxes, names, outdir)
        print(f"\nGuardado{'s' if len(paths) > 1 else ''}:")
        for p in paths:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
