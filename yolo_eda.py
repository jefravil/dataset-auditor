#!/usr/bin/env python3
"""
EDA exploratorio de etiquetas YOLO — tamano de bounding boxes, cajas pequenas,
duplicados y conflictos de clase.

Analiza:
  - Integridad (valores fuera de rango, cajas invalidas, labels huerfanos)
  - DUPLICADOS: cajas exactamente repetidas, casi-duplicadas (IoU alto) y
    CONFLICTOS (misma caja con clases distintas, ej. disease vs healthy)
  - Distribucion de clases y desbalance
  - Geometria: area, w, h, aspect ratio
  - Analisis de "cajas pequenas" para elegir umbral (general, por clase y combinado)
  - Objetos por imagen (densidad) -> decision de max_det y tiling/SAHI
  - Consistencia entre splits (clases y tamanos) -> confiabilidad de metricas
  - Posicion de centros (sesgo espacial) -> decision de augmentacion
  Cada .txt termina con RECOMENDACIONES condicionadas al resultado obtenido.
  - (Opcional) LIMPIEZA EN SITIO: reasigna pequenas a clase nueva y/o elimina
    duplicados exactos SOBREESCRIBIENDO los .txt originales (sin backup)

Uso: edita el bloque CONFIGURACION de abajo (DATASET_ROOT, RUN_ANALYSIS,
RUN_DEDUP, RUN_REASSIGN, ...) y corre:
    python yolo_eda.py

Los CSVs y graficas del analisis se guardan en OUTDIR (por defecto la carpeta
'yolo_eda_out/' junto a este script).

Formato YOLO por linea:  class_id  x_center  y_center  width  height   (normalizado [0,1])
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================================== #
#                             CONFIGURACION                                    #
#      (todo lo ajustable esta aqui arriba; edita a gusto y vuelve a correr)   #
# =========================================================================== #

# ---- Rutas ----
DATASET_ROOT = "/home/air/Cocoa_Detection.v3i.yolov8"
                        # raiz estilo Roboflow (contiene train/valid/test)
LABELS_DIR   = None     # modo carpeta unica: carpeta con .txt (si la defines,
                        # se ignora DATASET_ROOT)
IMAGES_DIR   = None     # modo carpeta unica: carpeta de imagenes (opcional)
NAMES_FILE   = None     # data.yaml o .txt con nombres de clase;
                        # None -> autodetecta DATASET_ROOT/data.yaml

# ---- Que ejecutar ----
RUN_ANALYSIS = True     # EDA completo: reportes en consola + CSVs y graficas en OUTDIR
RUN_DEDUP    = False    # elimina duplicados EXACTOS (misma clase y coords)
                        # sobreescribiendo los .txt ORIGINALES, sin backup.
                        # Los conflictos de clase NUNCA se tocan en automatico:
                        # revisalos a mano con duplicados.csv.
RUN_REASSIGN = False    # reasigna cajas pequenas a la clase nueva, tambien EN SITIO.
                        # Si corres analisis + limpieza en la misma pasada, las
                        # graficas reflejan el estado ANTES de la limpieza.

# ---- Definicion de "caja pequena" ----
# Una caja se considera "pequena" si su LADO MENOR -min(w, h)- medido a la
# resolucion de ENTRENAMIENTO (imgsz) queda por debajo de SMALL_MIN_SIDE_PX.
#
#   Por que el lado MENOR y no el area ni ambos lados:
#     la dificultad de detectar un objeto la manda su dimension mas corta. Una
#     caja de 200x8 px es "delgada": al pasar por los strides de la red (que en
#     YOLO reducen /8, /16, /32) esos 8 px colapsan a ~1 celda y el objeto se
#     vuelve casi invisible, aunque sea ancho. Por eso min(w,h), NO w*h ni "12
#     px de lado en un cuadrado".
#
#   Por que "a imgsz" y no en pixeles de la imagen original:
#     las coords YOLO son NORMALIZADAS [0,1] (fraccion de la imagen). Antes de
#     entrenar, TODAS las imagenes se reescalan a imgsz (aqui 640), asi que lo
#     que ve la red es  min(w,h) * imgsz  px, sin importar si la imagen original
#     medía 64x64 o 1024x1024. Una caja que ocupa el 5% del ancho es 0.05*640=32
#     px para la red venga de donde venga. => Cambiar la resolucion ORIGINAL de
#     las imagenes NO mueve este analisis; cambiar imgsz (NET_INPUT_SIZE) SI.
#     (Es una aproximacion: asume reescalado cuadrado; con letterbox varia poco.)
#
#   Como elegir el umbral: corre el analisis y mira cajas_pequenas.png /
#   cajaspequenas.txt; la CDF te dice que % de cajas cortas con cada valor.
#   Regla practica: por debajo de ~8-12 px @ imgsz el objeto es casi inaprendible.
NET_INPUT_SIZE    = 640     # resolucion de entrenamiento (imgsz). Si entrenas a
                            # 1024, ponlo en 1024 y el umbral se recalibra solo.
SMALL_MIN_SIDE_PX = 12      # umbral en px @ imgsz: min(w,h)*NET_INPUT_SIZE < esto
                            # -> caja pequena. Sube/baja este numero a gusto.
# Alternativa por AREA normalizada; si no es None, tiene prioridad sobre min_side:
SMALL_AREA_NORM   = None    # ej. 0.001 -> pequena si (w*h) < 0.001

# ---- Duplicados ----
DUP_IOU_THR  = 0.80     # IoU minimo para marcar dos cajas como casi-duplicadas.
                        # Bajarlo (0.6-0.7) caza mas re-anotaciones desplazadas, pero
                        # puede marcar objetos distintos que genuinamente se solapan.

# ---- Reasignacion de pequenas a una clase nueva ----
SMALL_CLASS_ID    = None    # id de la clase nueva; si None -> max(class_id) + 1
SMALL_CLASS_NAME  = "bbpequenos"

# ---- Salida del analisis (CSVs y PNGs) ----
OUTDIR  = "yolo_eda_out"    # si es relativa, se crea JUNTO A ESTE SCRIPT;
                            # tambien puedes poner una ruta absoluta
FIG_DPI = 130
MAX_CLASES_GRAFICAS = 12    # con mas clases que esto (ej. COCO=80), las
                            # graficas y tablas POR CLASE se limitan a las mas
                            # frecuentes para seguir siendo legibles

# =========================================================================== #
#                          FIN DE LA CONFIGURACION                             #
# =========================================================================== #

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# Regla de "pequeno"
# --------------------------------------------------------------------------- #
def is_small_wh(w, h):
    if SMALL_AREA_NORM is not None:
        return (w * h) < SMALL_AREA_NORM
    return min(w, h) * NET_INPUT_SIZE < SMALL_MIN_SIDE_PX


def small_threshold_norm():
    if SMALL_AREA_NORM is not None:
        return "area", SMALL_AREA_NORM
    return "min_side", SMALL_MIN_SIDE_PX / NET_INPUT_SIZE


# --------------------------------------------------------------------------- #
# Nombres de clase
# --------------------------------------------------------------------------- #
def load_class_names(names_path):
    if names_path is None:
        return None
    p = Path(names_path)
    if not p.exists():
        print(f"[aviso] no existe {names_path}, se usaran IDs numericos.")
        return None
    if p.suffix in (".yaml", ".yml"):
        try:
            import yaml
            with open(p) as f:
                data = yaml.safe_load(f)
            names = data.get("names")
            if isinstance(names, dict):
                return {int(k): v for k, v in names.items()}
            if isinstance(names, list):
                return {i: n for i, n in enumerate(names)}
        except Exception as e:
            print(f"[aviso] no se pudo parsear el yaml ({e}); IDs numericos.")
            return None
    else:
        with open(p) as f:
            names = [ln.strip() for ln in f if ln.strip()]
        return {i: n for i, n in enumerate(names)}
    return None


def cname(cid, names):
    if names and cid in names:
        return f"{cid} ({names[cid]})"
    return str(cid)


def _caso(aplica, valor=""):
    """Marca la fila de una tabla de recomendaciones que aplica a ESTE dataset."""
    if not aplica:
        return ""
    return "   <- TU CASO" + (f" ({valor})" if valor else "")


# --------------------------------------------------------------------------- #
# Descubrimiento de splits (estructura Roboflow: root/{train,valid,test}/labels)
# --------------------------------------------------------------------------- #
def discover_splits(root):
    root = Path(root)
    order = {"train": 0, "valid": 1, "val": 1, "test": 2}
    splits = []
    for sub in sorted(root.iterdir(), key=lambda p: (order.get(p.name, 99), p.name)):
        if sub.is_dir() and (sub / "labels").is_dir():
            img_dir = sub / "images" if (sub / "images").is_dir() else None
            splits.append((sub.name, sub / "labels", img_dir))
    if not splits:
        sys.exit(f"[error] no se encontraron subcarpetas con 'labels/' dentro de {root}")
    return splits


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_labels(sources):
    """sources: lista de (split, labels_dir, images_dir). split puede ser ''. """
    rows = []
    issues = {"out_of_range": [], "nonpositive_wh": [], "box_exceeds": [],
              "bad_format": [], "missing_image": []}
    files_per_split, empty_per_split = {}, {}

    for split, labels_dir, images_dir in sources:
        labels_dir = Path(labels_dir)
        txt_files = sorted(labels_dir.glob("*.txt"))
        files_per_split[split] = len(txt_files)
        empty_per_split[split] = 0
        tag = f"{split}/" if split else ""

        img_dims = {}
        if images_dir:
            from PIL import Image
            images_dir = Path(images_dir)
            stem_to_img = {}
            for ext in IMG_EXTS:
                for img in list(images_dir.glob(f"*{ext}")) + list(images_dir.glob(f"*{ext.upper()}")):
                    stem_to_img[img.stem] = img
            for stem, img_path in stem_to_img.items():
                try:
                    with Image.open(img_path) as im:
                        img_dims[stem] = im.size
                except Exception:
                    pass

        for txt in txt_files:
            stem = txt.stem
            has_img = stem in img_dims
            if images_dir and not has_img:
                issues["missing_image"].append(f"{tag}{txt.name}")

            with open(txt) as f:
                raw = [ln.strip() for ln in f]
            lines = [(i + 1, s) for i, s in enumerate(raw) if s]
            if not lines:
                empty_per_split[split] += 1
                continue

            for lineno, s in lines:
                parts = s.split()
                if len(parts) != 5:
                    issues["bad_format"].append(f"{tag}{txt.name}:L{lineno}")
                    continue
                try:
                    cls = int(float(parts[0]))
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    issues["bad_format"].append(f"{tag}{txt.name}:L{lineno}")
                    continue

                if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)):
                    issues["out_of_range"].append(f"{tag}{txt.name}:L{lineno}")
                if w <= 0 or h <= 0:
                    issues["nonpositive_wh"].append(f"{tag}{txt.name}:L{lineno}")
                if (xc - w/2 < -1e-6 or xc + w/2 > 1+1e-6 or
                        yc - h/2 < -1e-6 or yc + h/2 > 1+1e-6):
                    issues["box_exceeds"].append(f"{tag}{txt.name}:L{lineno}")

                rec = {"split": split, "file": txt.name, "line": lineno,
                       "class_id": cls, "x_center": xc, "y_center": yc,
                       "w_norm": w, "h_norm": h, "area_norm": w * h,
                       "aspect_ratio": w / h if h > 0 else np.nan,
                       "min_side_px": min(w, h) * NET_INPUT_SIZE}
                if has_img:
                    W, H = img_dims[stem]
                    rec.update({"img_w": W, "img_h": H,
                                "w_px": w * W, "h_px": h * H,
                                "area_px": (w * W) * (h * H)})
                rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["is_small"] = df.apply(lambda r: is_small_wh(r["w_norm"], r["h_norm"]), axis=1)
    return df, issues, files_per_split, empty_per_split


# --------------------------------------------------------------------------- #
# Duplicados y conflictos
# --------------------------------------------------------------------------- #
def iou_xywh(a, b):
    """IoU entre dos cajas [xc, yc, w, h]."""
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def find_duplicates(df):
    """Devuelve (exactos, casi_misma_clase, conflictos) como listas de dicts."""
    exact, near_same, conflicts = [], [], []
    cols = ["class_id", "x_center", "y_center", "w_norm", "h_norm", "line"]
    for (split, fname), g in df.groupby(["split", "file"], sort=False):
        arr = g[cols].to_numpy()
        n = len(arr)
        seen = {}
        for row in arr:
            key = (int(row[0]), row[1], row[2], row[3], row[4])
            if key in seen:
                exact.append({"split": split, "file": fname,
                              "line_a": int(seen[key]), "line_b": int(row[5]),
                              "class_a": int(row[0]), "class_b": int(row[0]),
                              "iou": 1.0, "tipo": "exacto"})
            else:
                seen[key] = row[5]
        for i in range(n):
            for j in range(i + 1, n):
                a, b = arr[i], arr[j]
                same_coords = bool((a[1:5] == b[1:5]).all())
                if same_coords and a[0] == b[0]:
                    continue  # ya contado como exacto
                iou = iou_xywh(a[1:5], b[1:5])
                if iou >= DUP_IOU_THR:
                    rec = {"split": split, "file": fname,
                           "line_a": int(a[5]), "line_b": int(b[5]),
                           "class_a": int(a[0]), "class_b": int(b[0]),
                           "iou": round(iou, 3)}
                    if a[0] != b[0]:
                        rec["tipo"] = "conflicto_clases"
                        conflicts.append(rec)
                    else:
                        rec["tipo"] = "casi_misma_clase"
                        near_same.append(rec)
    return exact, near_same, conflicts


def print_duplicates(exact, near_same, conflicts, names, outdir):
    line = "=" * 70
    print(f"\n{line}\nDUPLICADOS Y CONFLICTOS DE CLASE  (IoU >= {DUP_IOU_THR})\n{line}")

    def show(lst, titulo, nmax=4):
        print(f"\n{titulo}: {len(lst)}")
        for r in lst[:nmax]:
            tag = f"{r['split']}/" if r["split"] else ""
            print(f"    {tag}{r['file']}  L{r['line_a']}[{cname(r['class_a'], names)}] "
                  f"vs L{r['line_b']}[{cname(r['class_b'], names)}]  IoU={r['iou']}")
        if len(lst) > nmax:
            print(f"    ... (+{len(lst)-nmax} mas, ver duplicados.csv)")

    show(exact, "Duplicados EXACTOS (misma clase y coords)")
    show(near_same, "Casi-duplicados, MISMA clase")
    show(conflicts, "CONFLICTOS: misma caja, CLASES DISTINTAS  <- revisar a mano")

    total = len(exact) + len(near_same) + len(conflicts)
    if total:
        all_rows = pd.DataFrame(exact + near_same + conflicts)
        path = outdir / "duplicados.csv"
        all_rows.to_csv(path, index=False)
        if conflicts:
            print("\n  [!] Los conflictos de clase son supervision contradictoria "
                  "(mismo objeto con dos etiquetas). No se corrigen en automatico: "
                  "hay que mirar la imagen y decidir la clase correcta.")
        return path
    print("  [ok] sin duplicados ni conflictos.")
    return None


# --------------------------------------------------------------------------- #
# Integridad + clases
# --------------------------------------------------------------------------- #
def print_integrity(df, issues, files_per_split, empty_per_split, names, outdir):
    L = []
    def w(s=""):        # imprime en consola Y guarda para el .txt
        print(s)
        L.append(s)

    line = "=" * 70
    n_files = sum(files_per_split.values())
    n_empty = sum(empty_per_split.values())
    w(f"{line}\nREPORTE DE INTEGRIDAD\n{line}")
    w(f"Archivos .txt procesados : {n_files}")
    w(f"Archivos vacios (sin obj): {n_empty}")
    w(f"Bounding boxes totales   : {len(df)}")
    if len(df):
        w(f"Objetos por imagen       : media {len(df)/max(n_files-n_empty,1):.2f}")

    boxes_per_split = {sp: int((df["split"] == sp).sum()) for sp in files_per_split}
    multi = len(files_per_split) > 1 or any(k for k in files_per_split)
    if multi:
        w("\nPor split:")
        for sp in files_per_split:
            w(f"  {sp or '(raiz)':8s}: {files_per_split[sp]:5d} archivos, "
              f"{boxes_per_split[sp]:6d} cajas, {empty_per_split[sp]} vacios")

    w("\nProblemas detectados:")
    labels = {"out_of_range": "coordenadas fuera de [0,1]",
              "nonpositive_wh": "ancho/alto <= 0",
              "box_exceeds": "caja se sale de la imagen",
              "bad_format": "formato de linea invalido",
              "missing_image": "label sin imagen correspondiente"}
    any_issue = False
    for k, desc in labels.items():
        n = len(issues[k])
        if n:
            any_issue = True
            ej = ", ".join(issues[k][:3])
            mas = f" (+{n-3} mas)" if n > 3 else ""
            w(f"  [!] {desc:40s}: {n:5d}  ej: {ej}{mas}")
    if not any_issue:
        w("  [ok] sin problemas de integridad.")

    w(f"\n{line}\nDISTRIBUCION DE CLASES\n{line}")
    counts = df["class_id"].value_counts().sort_index()
    total = counts.sum()
    for cid, c in counts.items():
        barra = "#" * int(40 * c / counts.max())
        w(f"  {cname(cid, names):24s} {c:6d}  {100*c/total:5.1f}%  {barra}")
    ratio = counts.max() / counts.min() if len(counts) > 1 else 1.0
    if len(counts) > 1:
        nota = "  <- considerable" if ratio > 10 else ""
        w(f"\n  Ratio desbalance (max/min): {ratio:.1f}x{nota}")

    # ---- Resumen legible (una frase; util para pegar a otra IA) ----
    partes = " / ".join(f"{sp or 'raiz'} {boxes_per_split[sp]:,}"
                        for sp in files_per_split)
    dist = " vs ".join(f"{names.get(cid, str(cid))} {c:,} ({100*c/total:.1f}%)"
                       for cid, c in counts.items())
    resumen = (f"Tienes {total:,} cajas ({partes}) y la distribucion es {dist}"
               + (f" — un desbalance de {ratio:.1f}x." if len(counts) > 1 else "."))
    w(f"\n{line}\nRESUMEN\n{line}")
    w(resumen)

    # ---- Recomendaciones condicionadas al resultado ----
    w(f"\n{line}\nRECOMENDACIONES SEGUN TU RESULTADO\n{line}")
    w('(la linea marcada con "<- TU CASO" es la que aplica a este dataset)')
    if len(counts) > 1:
        minor = counts.idxmin()
        w(f"\nDesbalance de clases (ratio max/min = {ratio:.1f}x):")
        w("  < 3x  : balanceado; entrena normal, sin pesos especiales"
          + _caso(ratio < 3, f"{ratio:.1f}x"))
        w("  3-10x : moderado; mira precision/recall POR CLASE (no solo el mAP"
          + _caso(3 <= ratio <= 10, f"{ratio:.1f}x"))
        w("          global) y considera ponderar la perdida u oversamplear la")
        w(f"          clase minoritaria ({cname(minor, names)})")
        w("  > 10x : severo; pondera la perdida Y re-muestrea; consigue mas"
          + _caso(ratio > 10, f"{ratio:.1f}x"))
        w("          ejemplos de la minoritaria antes de confiar en el modelo")

    n_issues = sum(len(v) for v in issues.values())
    w(f"\nProblemas de integridad (total = {n_issues}):")
    w("  = 0 : datos limpios; nada que corregir" + _caso(n_issues == 0))
    w("  > 0 : corrigelos ANTES de entrenar; cajas invalidas o labels sin"
      + _caso(n_issues > 0, str(n_issues)))
    w("        imagen ensucian la perdida y las metricas")

    path = outdir / "integridad.txt"
    path.write_text("\n".join(L) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Cajas pequenas
# --------------------------------------------------------------------------- #
def _px_xticks(axh):
    """El histograma tiene el eje X en log10(px). Esto pone debajo de cada marca
    su equivalente en px reales (10**valor), para leerlo directo en pixeles.
    Las marcas se eligen segun el rango real de los datos (sirve para cualquier
    imgsz/dataset)."""
    lo, hi = axh.get_xlim()
    ticks = [t for t in np.arange(-1.0, 4.51, 0.5) if lo <= t <= hi]
    if len(ticks) < 2:
        return  # rango raro: se dejan las marcas automaticas
    def px(t):
        v = 10 ** t
        return f"{v:.1f}px" if v < 3 else f"{v:.0f}px"
    axh.set_xticks(ticks)
    axh.set_xticklabels([f"{t:.1f}\n({px(t)})" for t in ticks])


def _px_cdf_xticks(axc):
    """La CDF tiene el eje X en px con escala log (por defecto sale 10^1, 10^2).
    Esto pone marcas explicitas en px reales que se van doblando (3,6,12,...)
    dentro del rango real de los datos, y quita las marcas menores del log."""
    lo, hi = axc.get_xlim()
    cand = [1, 2] + [3 * 2 ** k for k in range(0, 11)]   # 1,2,3,6,...,3072
    ticks = [t for t in cand if lo < t < hi]
    if len(ticks) < 3:
        return  # rango raro: se dejan las marcas automaticas
    axc.set_xticks(ticks)
    axc.set_xticklabels([f"{t}px" for t in ticks])
    axc.minorticks_off()


def analyze_small_boxes(df, names, outdir):
    L = []
    def w(s=""):        # imprime en consola Y guarda para cajaspequenas.txt
        print(s)
        L.append(s)

    line = "=" * 70
    mode, thr = small_threshold_norm()
    ms = df["min_side_px"].to_numpy()
    n_small = int(df["is_small"].sum())

    w(f"{line}\nANALISIS DE CAJAS PEQUENAS\n{line}")
    w(f"Criterio actual: 'pequena' si el LADO MENOR de la caja, medido a la")
    w(f"resolucion de entrenamiento (imgsz={NET_INPUT_SIZE}px), cae por debajo del")
    w(f"umbral. Las coords YOLO son normalizadas, asi que esto NO depende del")
    w(f"tamano original de la imagen (64x64 o 1024x1024 dan lo mismo), solo de imgsz.")
    if mode == "min_side":
        w(f"  umbral = min(w,h) * {NET_INPUT_SIZE} < {SMALL_MIN_SIDE_PX} px")
        w(f"           (equivale a min(w,h) normalizado < {thr:.4f})")
    else:
        w(f"  umbral = area normalizada (w*h) < {SMALL_AREA_NORM}")

    w(f"\nCajas pequenas: {n_small} de {len(df)}  ({100*n_small/len(df):.1f}%)")

    w("\nEstadisticas del lado menor (px @ imgsz):")
    q = np.percentile(ms, [5, 25, 50, 75, 95])
    w(f"  minimo      : {ms.min():.1f}")
    w(f"  percentil 5 : {q[0]:.1f}")
    w(f"  Q1 (25%)    : {q[1]:.1f}")
    w(f"  mediana     : {q[2]:.1f}")
    w(f"  Q3 (75%)    : {q[3]:.1f}")
    w(f"  percentil 95: {q[4]:.1f}")
    w(f"  maximo      : {ms.max():.1f}")
    w(f"  media       : {ms.mean():.1f}")

    # Con muchas clases (ej. COCO=80) las tablas/graficas por clase se limitan
    # a las MAX_CLASES_GRAFICAS mas frecuentes para que sigan siendo legibles.
    cids_all = sorted(df["class_id"].unique())
    top = df["class_id"].value_counts().index.tolist()[:MAX_CLASES_GRAFICAS]
    cids = sorted(top)
    recorte = len(cids_all) - len(cids)

    w("\nPequenas por clase:")
    g = df.groupby("class_id")["is_small"].agg(["sum", "count"])
    for cid in cids:
        row = g.loc[cid]
        pct = 100 * row["sum"] / row["count"]
        w(f"  {cname(cid, names):24s} {int(row['sum']):5d}/{int(row['count']):<5d}  ({pct:5.1f}%)")
    if recorte:
        w(f"  ... (+{recorte} clases menos frecuentes omitidas; "
          f"sube MAX_CLASES_GRAFICAS para verlas)")

    # ---- Estadisticas del lado menor POR CLASE ----
    ms_by = {cid: df.loc[df["class_id"] == cid, "min_side_px"].to_numpy()
             for cid in cids}
    w("\nEstadisticas del lado menor POR CLASE (px @ imgsz):")
    w(f"  {'clase':22s} {'p5':>5} {'Q1':>5} {'mediana':>8} {'Q3':>5} {'p95':>6}")
    for cid in cids:
        qc = np.percentile(ms_by[cid], [5, 25, 50, 75, 95])
        w(f"  {cname(cid, names):22s} {qc[0]:>5.0f} {qc[1]:>5.0f} "
          f"{qc[2]:>8.0f} {qc[3]:>5.0f} {qc[4]:>6.0f}")

    w(f"\nTabla de decision (lado menor en px @ imgsz={NET_INPUT_SIZE}):")
    w(f"  {'umbral px':>10} | {'% cajas por debajo':>18} | {'n cajas':>8}")
    cands = [4, 6, 8, 10, 12, 16, 20, 24, 32]
    for cand in cands:
        below = int((ms < cand).sum())
        w(f"  {cand:>10} | {100*below/len(ms):>17.1f}% | {below:>8}")

    # ---- Tabla de decision POR CLASE (% de cada clase por debajo del umbral) ----
    w(f"\nTabla de decision POR CLASE (% de cada clase por debajo del umbral):")
    w("  " + f"{'umbral px':>10}" + "".join(f" | {cname(c, names):>13}" for c in cids))
    for cand in cands:
        fila = "  " + f"{cand:>10}"
        for c in cids:
            fila += f" | {100*(ms_by[c] < cand).mean():>12.1f}%"
        w(fila)

    # ---- Resumen legible (para pegar a otra IA) ----
    thr_desc = (f"{SMALL_MIN_SIDE_PX}px @ imgsz={NET_INPUT_SIZE}"
                if mode == "min_side" else f"area normalizada < {SMALL_AREA_NORM}")
    peor = g["sum"].div(g["count"]).idxmax()
    w(f"\n{line}\nRESUMEN\n{line}")
    w(f"Con el umbral actual de {thr_desc}, "
      f"{n_small} de {len(df)} cajas ({100*n_small/len(df):.1f}%) son pequenas. "
      f"El lado menor tiene mediana {q[2]:.0f}px y percentil 5 en {q[0]:.0f}px "
      f"(rango {ms.min():.0f}-{ms.max():.0f}px). La clase con mayor proporcion de "
      f"cajas pequenas es {cname(peor, names)} "
      f"({100*g.loc[peor,'sum']/g.loc[peor,'count']:.1f}%). Recuerda que esto se "
      f"mide a imgsz={NET_INPUT_SIZE}; entrenar a mayor resolucion reduce el % de pequenas.")

    if len(cids) > 1 and mode == "min_side":
        med = {c: float(np.median(ms_by[c])) for c in cids}
        mayor, menor = max(med, key=med.get), min(med, key=med.get)
        pct_thr = {c: 100*(ms_by[c] < SMALL_MIN_SIDE_PX).mean() for c in cids}
        w(f"\nPor clase: por debajo del umbral ({SMALL_MIN_SIDE_PX}px) las clases "
          f"tienen: "
          + ", ".join(f"{cname(c, names)} {pct_thr[c]:.1f}%" for c in cids)
          + f". La clase mas grande es {cname(mayor, names)} (mediana "
          f"{med[mayor]:.0f}px) y la mas chica {cname(menor, names)} (mediana "
          f"{med[menor]:.0f}px).")

    # ---- Recomendaciones condicionadas al resultado ----
    pct_small = 100 * n_small / len(df)
    w(f"\n{line}\nRECOMENDACIONES SEGUN TU RESULTADO\n{line}")
    w('(la linea marcada con "<- TU CASO" es la que aplica a este dataset)')
    w(f"\n% de cajas pequenas con el umbral actual ({thr_desc}) = {pct_small:.1f}%:")
    w("  < 3%   : ignorable; entrena a la resolucion actual sin cambios"
      + _caso(pct_small < 3, f"{pct_small:.1f}%"))
    w("  3-10%  : sube un escalon el imgsz si tu GPU lo permite"
      + _caso(3 <= pct_small < 10, f"{pct_small:.1f}%"))
    w("  10-25% : sube imgsz (ej. 640 -> 960/1024; en RF-DETR usa multiplos"
      + _caso(10 <= pct_small < 25, f"{pct_small:.1f}%"))
    w("           de 56, ej. 672/728/1008) y evalua tiling/SAHI (ver tambien")
    w("           objetos_por_imagen.txt)")
    w("  >= 25% : dominado por objetos pequenos: imgsz alto + tiling casi"
      + _caso(pct_small >= 25, f"{pct_small:.1f}%"))
    w("           obligatorio, o recaptura las tomas mas de cerca")
    w("\nNota: si subes imgsz, este analisis se recalibra solo cambiando")
    w("NET_INPUT_SIZE y volviendo a correr; el % de pequenas bajara.")

    txt_path = outdir / "cajaspequenas.txt"
    txt_path.write_text("\n".join(L) + "\n")

    fig, (axh, axc) = plt.subplots(1, 2, figsize=(14, 5.5))
    thr_px = SMALL_MIN_SIDE_PX if mode == "min_side" else None

    pos = ms[ms > 0]
    axh.hist(np.log10(pos), bins=60, color="#4C72B0", edgecolor="white", lw=0.3)
    axh.set_xlabel("log10(lado menor en px @ imgsz)")
    axh.set_ylabel("frecuencia")
    axh.set_title("Distribucion del lado menor")
    if thr_px:
        axh.axvline(np.log10(thr_px), color="crimson", ls="--", lw=2,
                    label=f"umbral {thr_px}px")
        axh.legend()
    axh.grid(alpha=0.2)
    _px_xticks(axh)

    xs = np.sort(ms)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    axc.plot(xs, 100 * ys, color="#333", lw=1.8)
    axc.set_xscale("log")
    axc.set_xlabel("lado menor en px @ imgsz (log)")
    axc.set_ylabel("% acumulado de cajas")
    axc.set_title("CDF — cuanto cortas segun el umbral")
    if thr_px:
        pct_below = 100 * (ms < thr_px).mean()
        axc.axvline(thr_px, color="crimson", ls="--", lw=2)
        axc.axhline(pct_below, color="crimson", ls=":", lw=1)
        axc.annotate(f"{thr_px}px -> {pct_below:.1f}% pequenas",
                     xy=(thr_px, pct_below), xytext=(thr_px*1.3, min(pct_below+6, 92)),
                     color="crimson", fontsize=10,
                     arrowprops=dict(arrowstyle="->", color="crimson"))
    axc.grid(alpha=0.2, which="both")
    _px_cdf_xticks(axc)

    fig.suptitle("Decision de umbral para cajas pequenas", fontsize=13, y=1.02)
    fig.tight_layout()
    path = outdir / "cajas_pequenas.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return [txt_path, path]


# --------------------------------------------------------------------------- #
# Cajas pequenas: version por clase + combinada con colores
# --------------------------------------------------------------------------- #
def _class_palette(n):
    if n <= 10:
        return [plt.cm.tab10(i) for i in range(n)]
    return [plt.cm.tab20(i % 20) for i in range(n)]


def _slug(s):
    return "".join(ch if ch.isalnum() else "_" for ch in str(s)).strip("_")


def _draw_hist_cdf(axh, axc, ms_arr, color, thr_px, bins, annotate=False):
    """Dibuja hist (izq) + CDF (der) del lado menor para UN conjunto de cajas."""
    pos = ms_arr[ms_arr > 0]
    axh.hist(np.log10(pos), bins=bins, color=color, edgecolor="white", lw=0.3)
    axh.set_xlabel("log10(lado menor en px @ imgsz)")
    axh.set_ylabel("frecuencia")
    axh.set_title("Distribucion del lado menor")
    if thr_px:
        axh.axvline(np.log10(thr_px), color="crimson", ls="--", lw=2,
                    label=f"umbral {thr_px}px")
        axh.legend()
    axh.grid(alpha=0.2)
    _px_xticks(axh)

    xs = np.sort(ms_arr)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    axc.plot(xs, 100 * ys, color=color, lw=1.8)
    axc.set_xscale("log")
    axc.set_xlabel("lado menor en px @ imgsz (log)")
    axc.set_ylabel("% acumulado de cajas")
    axc.set_title("CDF — cuanto cortas segun el umbral")
    if thr_px:
        pct_below = 100 * (ms_arr < thr_px).mean()
        axc.axvline(thr_px, color="crimson", ls="--", lw=2)
        axc.axhline(pct_below, color="crimson", ls=":", lw=1)
        if annotate:
            axc.annotate(f"{thr_px}px -> {pct_below:.1f}% pequenas",
                         xy=(thr_px, pct_below),
                         xytext=(thr_px*1.3, min(pct_below+6, 92)),
                         color="crimson", fontsize=10,
                         arrowprops=dict(arrowstyle="->", color="crimson"))
    axc.grid(alpha=0.2, which="both")
    _px_cdf_xticks(axc)


def plot_small_boxes_by_class(df, names, outdir):
    """Genera: una figura hist+CDF por CADA clase, y una COMBINADA con las
    clases superpuestas en colores. Con mas de MAX_CLASES_GRAFICAS clases se
    grafican solo las mas frecuentes. Devuelve la lista de rutas generadas."""
    mode, _ = small_threshold_norm()
    thr_px = SMALL_MIN_SIDE_PX if mode == "min_side" else None

    cids_all = sorted(df["class_id"].unique())
    cids = sorted(df["class_id"].value_counts().index.tolist()[:MAX_CLASES_GRAFICAS])
    if len(cids_all) > len(cids):
        print(f"[aviso] {len(cids_all)} clases; se grafican solo las "
              f"{len(cids)} mas frecuentes (MAX_CLASES_GRAFICAS)")
    colors = _class_palette(len(cids))
    color_of = {cid: colors[i] for i, cid in enumerate(cids)}
    ms_by = {cid: df.loc[df["class_id"] == cid, "min_side_px"].to_numpy()
             for cid in cids}

    # bins compartidos (mismo eje log para todas las figuras -> comparables)
    pos_all = df["min_side_px"].to_numpy()
    pos_all = pos_all[pos_all > 0]
    if len(pos_all) == 0:
        print("[aviso] todas las cajas tienen tamano <= 0; se omiten las "
              "graficas por clase")
        return []
    bins = np.linspace(np.log10(pos_all.min()), np.log10(pos_all.max()), 61)

    generated = []

    # ---------- Combinada (barras agrupadas por clase + CDF por clase) ----------
    fig, (axh, axc) = plt.subplots(1, 2, figsize=(14, 5.5))
    logdata = [np.log10(ms_by[c][ms_by[c] > 0]) for c in cids]
    axh.hist(logdata, bins=bins, color=[color_of[c] for c in cids],
             label=[cname(c, names) for c in cids], edgecolor="white", lw=0.2)
    axh.set_xlabel("log10(lado menor en px @ imgsz)")
    axh.set_ylabel("frecuencia")
    axh.set_title("Distribucion del lado menor por clase")
    if thr_px:
        axh.axvline(np.log10(thr_px), color="crimson", ls="--", lw=2,
                    label=f"umbral {thr_px}px")
    axh.legend()
    axh.grid(alpha=0.2)
    _px_xticks(axh)

    for c in cids:
        ms_c = ms_by[c]
        xs = np.sort(ms_c)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        lbl = cname(c, names)
        if thr_px:
            lbl += f"  ({100*(ms_c < thr_px).mean():.1f}% < {thr_px}px)"
        axc.plot(xs, 100 * ys, color=color_of[c], lw=1.8, label=lbl)
    axc.set_xscale("log")
    axc.set_xlabel("lado menor en px @ imgsz (log)")
    axc.set_ylabel("% acumulado de cajas")
    axc.set_title("CDF por clase — cuanto cortas segun el umbral")
    if thr_px:
        axc.axvline(thr_px, color="crimson", ls="--", lw=1.5)
    axc.legend(fontsize=9)
    axc.grid(alpha=0.2, which="both")
    _px_cdf_xticks(axc)

    fig.suptitle("Cajas pequenas por clase (combinado)", fontsize=13, y=1.02)
    fig.tight_layout()
    path = outdir / "cajas_pequenas_combinado.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    generated.append(path)

    # ---------- Una figura por cada clase ----------
    for c in cids:
        fig, (axh, axc) = plt.subplots(1, 2, figsize=(14, 5.5))
        _draw_hist_cdf(axh, axc, ms_by[c], color_of[c], thr_px, bins, annotate=True)
        n_c = len(ms_by[c])
        n_small_c = int((ms_by[c] < thr_px).sum()) if thr_px else 0
        extra = (f"  —  {n_small_c}/{n_c} pequenas "
                 f"({100*n_small_c/max(n_c,1):.1f}%)" if thr_px else "")
        fig.suptitle(f"Cajas pequenas — clase {cname(c, names)}{extra}",
                     fontsize=13, y=1.02)
        fig.tight_layout()
        path = outdir / f"cajas_pequenas_{_slug(names.get(c, c))}.png"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig)
        generated.append(path)

    return generated


# --------------------------------------------------------------------------- #
# Objetos por imagen (densidad / aglomeracion)
# --------------------------------------------------------------------------- #
def analyze_objects_per_image(df, files_per_split, empty_per_split, outdir):
    L = []
    def w(s=""):
        print(s)
        L.append(s)

    line = "=" * 70
    per_img = df.groupby(["split", "file"]).size()
    counts_by = {}
    for sp in files_per_split:
        try:
            c = per_img.loc[sp].to_numpy()
        except KeyError:
            c = np.array([], dtype=int)
        zeros = np.zeros(empty_per_split.get(sp, 0), dtype=int)
        counts_by[sp] = np.concatenate([c, zeros])
    allc = np.concatenate(list(counts_by.values()))

    w(f"\n{line}\nOBJETOS POR IMAGEN (DENSIDAD)\n{line}")
    w("Cuantas cajas hay en cada imagen (las imagenes vacias cuentan como 0).")
    w(f"\n  {'split':8s} {'imagenes':>9} {'media':>7} {'mediana':>8} "
      f"{'p95':>5} {'p99':>5} {'max':>5}")
    def fila(nombre, arr):
        w(f"  {nombre:8s} {len(arr):>9} {arr.mean():>7.1f} "
          f"{np.median(arr):>8.0f} {np.percentile(arr, 95):>5.0f} "
          f"{np.percentile(arr, 99):>5.0f} {int(arr.max()):>5}")
    for sp in files_per_split:
        if len(counts_by[sp]):
            fila(sp or "(raiz)", counts_by[sp])
    fila("GLOBAL", allc)

    med, p95, p99, mx = (np.median(allc), np.percentile(allc, 95),
                         np.percentile(allc, 99), int(allc.max()))
    pct_small = 100 * df["is_small"].mean()

    # ---- Recomendaciones condicionadas al resultado ----
    w(f"\n{line}\nRECOMENDACIONES SEGUN TU RESULTADO\n{line}")
    w('(la linea marcada con "<- TU CASO" es la que aplica a este dataset)')
    w(f"\nLimite de detecciones del modelo (max observado = {mx}, p99 = {p99:.0f}):")
    w("  max <= 100     : los limites por defecto sobran (RF-DETR num_queries=300,"
      + _caso(mx <= 100, f"max={mx}"))
    w("                   YOLO max_det=300); no cambies nada")
    w("  max 100-300    : dentro del default pero con poco margen; configura"
      + _caso(100 < mx <= 300, f"max={mx}"))
    w(f"                   max_det/num_queries >= 2 x p99 (aqui >= {2*p99:.0f})")
    w("  max > 300      : OBLIGATORIO subir max_det/num_queries por encima del"
      + _caso(mx > 300, f"max={mx}"))
    w("                   maximo, o el modelo dejara objetos sin detectar")

    w(f"\nTiling/SAHI (densidad p95 = {p95:.0f} objetos; cajas pequenas = {pct_small:.1f}%):")
    w("  p95 < 10  y pequenas < 10%  : no vale la pena el tiling"
      + _caso(p95 < 10 and pct_small < 10))
    w("  p95 < 10  y pequenas >= 10% : evalua tiling SOLO por los objetos"
      + _caso(p95 < 10 and pct_small >= 10, f"p95={p95:.0f}, peq={pct_small:.1f}%"))
    w("                                pequenos (o simplemente sube imgsz)")
    w("  p95 >= 10 y pequenas >= 10% : escenas densas Y pequenas: tiling/SAHI"
      + _caso(p95 >= 10 and pct_small >= 10, f"p95={p95:.0f}, peq={pct_small:.1f}%"))
    w("                                recomendado (entrena y/o infiere por tiles)")
    w("  p95 >= 10 y pequenas < 10%  : densidad alta pero tamanos manejables;"
      + _caso(p95 >= 10 and pct_small < 10))
    w("                                prioriza subir imgsz antes que tiling")

    txt_path = outdir / "objetos_por_imagen.txt"
    txt_path.write_text("\n".join(L) + "\n")

    # ---- Grafica ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = (np.arange(0, mx + 2) - 0.5) if mx <= 80 else 60
    ax.hist(allc, bins=bins, color="#4C72B0", edgecolor="white", lw=0.3)
    ax.set_yscale("log")
    ax.axvline(med, color="#2ca02c", ls="--", lw=2, label=f"mediana {med:.0f}")
    ax.axvline(p95, color="#ff7f0e", ls="--", lw=2, label=f"p95 {p95:.0f}")
    ax.axvline(mx, color="crimson", ls="--", lw=2, label=f"max {mx}")
    ax.set_xlabel("objetos por imagen")
    ax.set_ylabel("n imagenes (escala log)")
    ax.set_title("Objetos por imagen (imagenes vacias = 0)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    png_path = outdir / "objetos_por_imagen.png"
    fig.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return [txt_path, png_path]


# --------------------------------------------------------------------------- #
# Consistencia entre splits (balance de clases y tamanos)
# --------------------------------------------------------------------------- #
SPLIT_COLORS = {"train": "#4C72B0", "valid": "#DD8452", "val": "#DD8452",
                "test": "#55A868"}


def analyze_split_consistency(df, names, files_per_split, outdir):
    splits = [sp for sp in files_per_split if sp and (df["split"] == sp).any()]
    if len(splits) < 2:
        return []

    L = []
    def w(s=""):
        print(s)
        L.append(s)

    line = "=" * 70
    cids = sorted(df["class_id"].unique())
    # para tablas y grafica se muestran solo las clases mas frecuentes;
    # el VEREDICTO de consistencia se calcula igual sobre TODAS las clases
    cids_show = sorted(df["class_id"].value_counts().index.tolist()[:MAX_CLASES_GRAFICAS])
    stats = {}
    for sp in splits:
        g = df[df["split"] == sp]
        stats[sp] = {
            "n": len(g),
            "med": float(g["min_side_px"].median()),
            "pct_small": 100 * float(g["is_small"].mean()),
            "class_pct": {c: 100 * float((g["class_id"] == c).mean()) for c in cids},
        }

    w(f"\n{line}\nCONSISTENCIA ENTRE SPLITS\n{line}")
    w("Si los splits de evaluacion no se parecen al de entrenamiento (clases o")
    w("tamanos), las metricas enganan: un split 'mas facil' infla los numeros.")
    head = f"  {'split':8s} {'cajas':>7}"
    for c in cids_show:
        head += f" {'%' + names.get(c, str(c)):>10}"
    head += f" {'med(px)':>8} {'%peq':>7}"
    w("\n" + head)
    for sp in splits:
        s = stats[sp]
        fila = f"  {sp:8s} {s['n']:>7}"
        for c in cids_show:
            fila += f" {s['class_pct'][c]:>10.1f}"
        fila += f" {s['med']:>8.0f} {s['pct_small']:>7.1f}"
        w(fila)
    if len(cids) > len(cids_show):
        w(f"  (%peq = % de cajas pequenas; se muestran {len(cids_show)} de "
          f"{len(cids)} clases, las mas frecuentes)")
    else:
        w("  (%peq = % de cajas pequenas segun el criterio configurado)")

    # diferencias de cada split contra el de referencia (train o el primero)
    ref = "train" if "train" in splits else splits[0]
    otros = [sp for sp in splits if sp != ref]
    class_diff = max(abs(stats[sp]["class_pct"][c] - stats[ref]["class_pct"][c])
                     for sp in otros for c in cids)
    med_diff = max(100 * abs(stats[sp]["med"] - stats[ref]["med"]) / stats[ref]["med"]
                   for sp in otros)
    small_diff = max(abs(stats[sp]["pct_small"] - stats[ref]["pct_small"])
                     for sp in otros)
    if class_diff < 2 and med_diff < 10 and small_diff < 2:
        nivel = 0
    elif class_diff < 5 and med_diff < 25 and small_diff < 5:
        nivel = 1
    else:
        nivel = 2
    facil = max(splits, key=lambda s: stats[s]["med"])

    w(f"\nDiferencias maximas contra '{ref}': clases {class_diff:.1f} pts, "
      f"mediana de tamano {med_diff:.1f}%, pequenas {small_diff:.1f} pts")

    # ---- Recomendaciones condicionadas al resultado ----
    w(f"\n{line}\nRECOMENDACIONES SEGUN TU RESULTADO\n{line}")
    w('(la linea marcada con "<- TU CASO" es la que aplica a este dataset)')
    w("\nVeredicto de consistencia:")
    w("  consistente     (clases <2 pts, mediana <10%, pequenas <2 pts):"
      + _caso(nivel == 0))
    w("      los splits se parecen; puedes confiar en las metricas de los")
    w("      splits de evaluacion para comparar modelos e hiperparametros")
    w("  desviacion leve (clases <5 pts, mediana <25%, pequenas <5 pts):"
      + _caso(nivel == 1))
    w("      usable, pero al comparar dos modelos con mAP parecido, elige")
    w("      mirando el split que se parezca mas a tu escenario real")
    w("  inconsistente   (supera alguno de los limites anteriores):"
      + _caso(nivel == 2))
    w("      re-haz el split estratificando por clase y tamano; el split")
    w(f"      mas 'facil' ahora es '{facil}' (objetos mas grandes) y sus")
    w("      metricas saldran infladas")

    txt_path = outdir / "consistencia_splits.txt"
    txt_path.write_text("\n".join(L) + "\n")

    # ---- Grafica: balance de clases + CDF de tamanos por split ----
    fig, (axb, axc) = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(cids_show))
    wid = 0.8 / len(splits)
    for i, sp in enumerate(splits):
        color = SPLIT_COLORS.get(sp, plt.cm.tab10(i % 10))
        vals = [stats[sp]["class_pct"][c] for c in cids_show]
        axb.bar(x - 0.4 + wid/2 + i*wid, vals, wid, label=sp, color=color)
    axb.set_xticks(x)
    axb.set_xticklabels([cname(c, names) for c in cids_show],
                        rotation=45 if len(cids_show) > 4 else 0,
                        ha="right" if len(cids_show) > 4 else "center")
    axb.set_ylabel("% de las cajas del split")
    axb.set_title("Balance de clases por split")
    axb.legend()
    axb.grid(alpha=0.2, axis="y")

    for i, sp in enumerate(splits):
        color = SPLIT_COLORS.get(sp, plt.cm.tab10(i % 10))
        xs = np.sort(df.loc[df["split"] == sp, "min_side_px"].to_numpy())
        ys = 100 * np.arange(1, len(xs) + 1) / len(xs)
        axc.plot(xs, ys, color=color, lw=1.8,
                 label=f"{sp} (mediana {stats[sp]['med']:.0f}px)")
    axc.set_xscale("log")
    if small_threshold_norm()[0] == "min_side":
        axc.axvline(SMALL_MIN_SIDE_PX, color="crimson", ls="--", lw=1.5,
                    label=f"umbral {SMALL_MIN_SIDE_PX}px")
    axc.set_xlabel("lado menor en px @ imgsz (log)")
    axc.set_ylabel("% acumulado de cajas")
    axc.set_title("Tamanos por split (CDF del lado menor)")
    axc.legend(fontsize=9)
    axc.grid(alpha=0.2, which="both")
    _px_cdf_xticks(axc)

    fig.suptitle("Consistencia entre splits", fontsize=13, y=1.02)
    fig.tight_layout()
    png_path = outdir / "consistencia_splits.png"
    fig.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return [txt_path, png_path]


# --------------------------------------------------------------------------- #
# Graficas generales
# --------------------------------------------------------------------------- #
def plot_histograms(df, prefix, outdir):
    cols = [("area_norm", "Area normalizada (w*h)", False),
            ("w_norm", "Ancho normalizado", False),
            ("h_norm", "Alto normalizado", False),
            ("aspect_ratio", "Aspect ratio (w/h)", True)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (col, title, logx) in zip(axes.ravel(), cols):
        data = df[col].dropna()
        if logx:
            data = data[data > 0]
            ax.hist(np.log10(data), bins=60, color="#4C72B0", edgecolor="white", lw=0.3)
            ax.set_xlabel(f"log10({col})")
            ax.axvline(0, color="crimson", ls="--", lw=1, label="ratio=1 (cuadrado)")
            ax.legend(fontsize=8)
        else:
            ax.hist(data, bins=60, color="#4C72B0", edgecolor="white", lw=0.3)
            ax.set_xlabel(col)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("frecuencia")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Distribuciones geometricas — {prefix}", fontsize=13, y=1.00)
    fig.tight_layout()
    path = outdir / f"hist_{prefix}.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_center_positions(df, outdir):
    L = []
    def w(s=""):
        print(s)
        L.append(s)

    line = "=" * 70
    centro = (df["x_center"].between(1/3, 2/3) &
              df["y_center"].between(1/3, 2/3))
    pct_centro = 100 * float(centro.mean())

    w(f"\n{line}\nPOSICION DE LOS CENTROS (SESGO ESPACIAL)\n{line}")
    w(f"Centros de caja en el tercio central de la imagen: {pct_centro:.1f}%")
    w("(referencia: repartidos uniformes seria ~11.1%; cuanto mas por encima,")
    w(" mas sesgo de 'objeto centrado por el fotografo')")

    # ---- Recomendaciones condicionadas al resultado ----
    w(f"\n{line}\nRECOMENDACIONES SEGUN TU RESULTADO\n{line}")
    w('(la linea marcada con "<- TU CASO" es la que aplica a este dataset)')
    w(f"\n% de centros en el tercio central = {pct_centro:.1f}%:")
    w("  <= 20% : sesgo bajo; la augmentacion estandar es suficiente"
      + _caso(pct_centro <= 20, f"{pct_centro:.1f}%"))
    w("  20-40% : sesgo moderado; asegura mosaic, random crop y traslaciones"
      + _caso(20 < pct_centro <= 40, f"{pct_centro:.1f}%"))
    w("           activas para que el modelo vea objetos cerca de los bordes")
    w("  > 40%  : sesgo fuerte; ademas de lo anterior, espera peor rendimiento"
      + _caso(pct_centro > 40, f"{pct_centro:.1f}%"))
    w("           en bordes con camara en movimiento (video real); considera")
    w("           crops descentrados agresivos al entrenar")

    txt_path = outdir / "centros.txt"
    txt_path.write_text("\n".join(L) + "\n")

    fig, ax = plt.subplots(figsize=(7, 7))
    hb = ax.hexbin(df["x_center"], df["y_center"], gridsize=40, cmap="viridis", mincnt=1)
    ax.set_xlim(0, 1); ax.set_ylim(1, 0)
    ax.set_xlabel("x_center"); ax.set_ylabel("y_center")
    ax.set_title("Posicion de los centros (sesgo espacial)")
    ax.set_aspect("equal")
    fig.colorbar(hb, ax=ax, label="conteo")
    path = outdir / "centros_heatmap.png"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return [txt_path, path]


# --------------------------------------------------------------------------- #
# Limpieza EN SITIO (reasignacion + dedup). Sobreescribe los .txt originales
# del dataset, sin copia de seguridad. Solo reescribe archivos que cambian;
# las lineas no afectadas conservan su texto original tal cual.
# --------------------------------------------------------------------------- #
def apply_label_changes(sources, df, names, do_reassign, do_dedup,
                        small_class_id=None):
    small_id = small_class_id
    if do_reassign and small_id is None:
        small_id = int(df["class_id"].max()) + 1

    line = "=" * 70
    print(f"\n{line}\nMODIFICACION DE LABELS EN SITIO\n{line}")
    ops = []
    if do_dedup:
        ops.append("eliminar duplicados exactos")
    if do_reassign:
        ops.append(f"reasignar pequenas -> clase '{SMALL_CLASS_NAME}' (id {small_id})")
    print("Operaciones: " + "; ".join(ops))
    print("[!] Se sobreescriben los .txt ORIGINALES del dataset (sin backup).")

    n_files = n_files_mod = n_dedup = n_reassigned = 0
    for split, labels_dir, _ in sources:
        for txt in sorted(Path(labels_dir).glob("*.txt")):
            n_files += 1
            out_lines, seen, changed = [], set(), False
            with open(txt) as f:
                for ln in f:
                    s = ln.strip()
                    if not s:
                        continue
                    parts = s.split()
                    if len(parts) != 5:
                        out_lines.append(s)
                        continue
                    try:
                        cls = int(float(parts[0]))
                        xc, yc, w, h = map(float, parts[1:])
                    except ValueError:
                        out_lines.append(s)
                        continue
                    if do_dedup and (cls, xc, yc, w, h) in seen:
                        n_dedup += 1
                        changed = True
                        continue
                    seen.add((cls, xc, yc, w, h))
                    if do_reassign and cls != small_id and is_small_wh(w, h):
                        n_reassigned += 1
                        changed = True
                        s = " ".join([str(small_id)] + parts[1:])
                    out_lines.append(s)
            if changed:
                n_files_mod += 1
                txt.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))

    print(f"\nArchivos revisados     : {n_files}")
    print(f"Archivos modificados   : {n_files_mod}")
    if do_dedup:
        print(f"Duplicados eliminados  : {n_dedup}")
    if do_reassign:
        print(f"Cajas reasignadas      : {n_reassigned}")
        print(f"\nRecuerda anadir '{SMALL_CLASS_NAME}' (id {small_id}) al data.yaml, ej:")
        base = [names[i] for i in sorted(names)] if names else ["..."]
        print(f"  nc: {small_id + 1}")
        print(f"  names: {base + [SMALL_CLASS_NAME]}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    if LABELS_DIR:
        sources = [("", Path(LABELS_DIR), Path(IMAGES_DIR) if IMAGES_DIR else None)]
        names_file = NAMES_FILE
    elif DATASET_ROOT:
        sources = discover_splits(DATASET_ROOT)
        print("Splits detectados: " + ", ".join(
            f"{s}({'img+lab' if i else 'solo lab'})" for s, _, i in sources))
        names_file = NAMES_FILE
        if names_file is None and (Path(DATASET_ROOT) / "data.yaml").exists():
            names_file = str(Path(DATASET_ROOT) / "data.yaml")
            print(f"Usando nombres de clase de {names_file}")
    else:
        sys.exit("[error] define DATASET_ROOT o LABELS_DIR en la CONFIGURACION.")

    if not (RUN_ANALYSIS or RUN_DEDUP or RUN_REASSIGN):
        sys.exit("[error] activa al menos una operacion: RUN_ANALYSIS, "
                 "RUN_DEDUP o RUN_REASSIGN.")

    outdir = Path(OUTDIR)
    if not outdir.is_absolute():
        outdir = Path(__file__).resolve().parent / outdir

    # names siempre es un dict ({} si no hay data.yaml): sin nombres, las
    # clases se reportan por su id numerico y nada se rompe
    names = load_class_names(names_file) or {}
    df, issues, files_per_split, empty_per_split = parse_labels(sources)
    if df.empty:
        sys.exit("[error] no se parsearon bounding boxes validos.")

    if RUN_ANALYSIS:
        outdir.mkdir(parents=True, exist_ok=True)
        generated = []
        generated.append(print_integrity(df, issues, files_per_split,
                                         empty_per_split, names, outdir))

        exact, near_same, conflicts = find_duplicates(df)
        dup_csv = print_duplicates(exact, near_same, conflicts, names, outdir)
        if dup_csv:
            generated.append(dup_csv)

        csv_path = outdir / "bboxes.csv"
        df.to_csv(csv_path, index=False)
        generated.append(csv_path)
        small_csv = outdir / "bboxes_pequenas.csv"
        df[df["is_small"]].to_csv(small_csv, index=False)
        generated.append(small_csv)

        generated += analyze_small_boxes(df, names, outdir)
        generated += plot_small_boxes_by_class(df, names, outdir)
        generated += analyze_objects_per_image(df, files_per_split,
                                               empty_per_split, outdir)
        generated += analyze_split_consistency(df, names, files_per_split, outdir)

        print("\nGenerando graficas...")
        generated.append(plot_histograms(df, "normalizado", outdir))
        generated += plot_center_positions(df, outdir)

        generated = [g for g in generated if g is not None]
        print(f"\n{'='*70}\nANALISIS LISTO. {len(generated)} archivos en '{outdir}/':")
        for g in generated:
            print(f"  - {g.name}")
        
        print(f"\n{'=' * 70}\nNOTAS FINALES\n{'=' * 70}")
        print("  - Estas recomendaciones no son absolutas: contrasta los umbrales con")
        print("    tu propio criterio y con investigaciones previas antes de decidir.")
        print("  - Haz siempre un respaldo antes de reemplazar tus labels originales.")
        print("  - Si un objeto es tan pequeno que ni siquiera se distingue su clase,")
        print(f"    reasignarlo a una clase aparte (ej. '{SMALL_CLASS_NAME}') evita meter")
        print("    ruido de etiqueta en tus clases principales sin perder la anotacion.")


    if RUN_DEDUP or RUN_REASSIGN:
        apply_label_changes(sources, df, names,
                            do_reassign=RUN_REASSIGN, do_dedup=RUN_DEDUP,
                            small_class_id=SMALL_CLASS_ID)


if __name__ == "__main__":
    main()