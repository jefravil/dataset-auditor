#!/usr/bin/env python3
"""
Analisis y limpieza de DUPLICADOS en labels YOLO (script independiente).

Detecta en cada archivo .txt:
  - exacto           : misma clase y coordenadas identicas (copia literal)
  - casi_misma_clase : misma clase, IoU >= DUP_IOU_THR (doble anotacion desplazada)
  - conflicto_clases : clases DISTINTAS, IoU >= DUP_IOU_THR (ej. disease vs healthy
                       sobre el mismo objeto -> supervision contradictoria)

Con RUN_ANALISIS escribe en OUTDIR:
  - duplicados.csv         : detalle par por par (archivo, lineas, clases, IoU)
  - resumen_duplicados.csv : conteo por tipo y por par de clases

La limpieza (BORRAR_* / RESOLVER_CONFLICTOS) sobreescribe los .txt ORIGINALES
del dataset EN SITIO, sin copia de seguridad. Las lineas que sobreviven
conservan su texto exacto. Corre primero solo el analisis, revisa los CSVs
y recien entonces activa la limpieza.

Uso: edita la CONFIGURACION y corre:
    python limpiar_duplicados.py
"""

import sys
from pathlib import Path

import pandas as pd

# =========================================================================== #
#                             CONFIGURACION                                    #
# =========================================================================== #

# ---- Rutas ----
DATASET_ROOT = "/home/air/Cocoa_Detection.v3i.yolov8"
                        # raiz estilo Roboflow (contiene train/valid/test)
NAMES_FILE   = None     # data.yaml con nombres; None -> autodetecta en DATASET_ROOT

# ---- Deteccion ----
DUP_IOU_THR  = 0.80     # IoU minimo para casi-duplicados y conflictos

# ---- Que ejecutar ----
RUN_ANALISIS = True     # escribe duplicados.csv y resumen_duplicados.csv en OUTDIR

BORRAR_EXACTOS = False  # borra las copias exactas EN SITIO (deja una por grupo)

BORRAR_CASI_DUPLICADOS = False
                        # de cada par MISMA clase con IoU >= DUP_IOU_THR conserva
                        # la primera caja (linea menor) y borra la otra

RESOLVER_CONFLICTOS = False
                        # misma caja con clases DISTINTAS: conserva la caja de
                        # CLASE_GANADORA y borra la de la otra clase.
                        # OJO: es una regla ciega; asume que TODOS los conflictos
                        # se resuelven a favor de esa clase. Revisa una muestra
                        # de imagenes antes de activarlo (VISUALIZAR_CONFLICTOS).
CLASE_GANADORA =  0     # id de la clase que se CONSERVA al resolver conflictos
                        # (mira tu data.yaml para saber que id es cada clase)

VISUALIZAR_CONFLICTOS = False
                        # abre una ventana con cada conflicto dibujado sobre su
                        # imagen original (panel izquierdo: imagen completa;
                        # derecho: zoom al conflicto). Controles:
                        #   -> / espacio = siguiente   <- = anterior   q = salir
                        # La caja de CLASE_GANADORA va en linea CONTINUA y la que
                        # se borraria en linea PUNTEADA. Si no hay entorno
                        # grafico, guarda PNGs en OUTDIR/conflictos/.
                        # Mientras este en True, la limpieza se DESACTIVA:
                        # primero revisar, despues borrar.
VISUALIZAR_N = None     # None = recorrer todos; un numero (ej. 5) = muestra
                        # aleatoria de ese tamano

# ---- Salida del analisis ----
OUTDIR = "yolo_eda_out"     # si es relativa, se crea JUNTO A ESTE SCRIPT

# =========================================================================== #
#                          FIN DE LA CONFIGURACION                             #
# =========================================================================== #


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
    return f"{cid} ({names[cid]})" if cid in names else str(cid)


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def parse_file(txt):
    """Devuelve (todas_las_lineas, cajas). todas_las_lineas = [(lineno, texto)]
    conserva el texto original de cada linea no vacia; cajas = [(lineno, cls,
    (xc,yc,w,h))] solo con las lineas parseables."""
    all_lines, boxes = [], []
    for i, raw in enumerate(txt.read_text().splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        all_lines.append((i, s))
        parts = s.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            coords = tuple(map(float, parts[1:]))
        except ValueError:
            continue
        boxes.append((i, cls, coords))
    return all_lines, boxes


def detect_in_file(boxes):
    """Clasifica los pares problematicos de un archivo.
    Devuelve lista de dicts: line_a, line_b, class_a, class_b, iou, tipo."""
    recs = []
    seen = {}
    for ln, cls, coords in boxes:
        key = (cls, coords)
        if key in seen:
            recs.append({"line_a": seen[key], "line_b": ln, "class_a": cls,
                         "class_b": cls, "iou": 1.0, "tipo": "exacto"})
        else:
            seen[key] = ln
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            la, ca, xa = boxes[i]
            lb, cb, xb = boxes[j]
            if ca == cb and xa == xb:
                continue  # ya contado como exacto
            iou = iou_xywh(xa, xb)
            if iou < DUP_IOU_THR:
                continue
            tipo = "conflicto_clases" if ca != cb else "casi_misma_clase"
            recs.append({"line_a": la, "line_b": lb, "class_a": ca,
                         "class_b": cb, "iou": round(iou, 3), "tipo": tipo})
    return recs


def plan_deletions(recs):
    """Decide que lineas borrar segun las variables BORRAR_*/RESOLVER_*.
    Los pares se procesan en orden y un par se ignora si una de sus cajas
    ya fue marcada (evita borrar de mas en cadenas A~B~C)."""
    delete = {}  # lineno -> motivo
    for r in recs:
        la, lb = r["line_a"], r["line_b"]
        if la in delete or lb in delete:
            continue
        if r["tipo"] == "exacto" and BORRAR_EXACTOS:
            delete[lb] = "exacto"
        elif r["tipo"] == "casi_misma_clase" and BORRAR_CASI_DUPLICADOS:
            delete[lb] = "casi_duplicado"
        elif r["tipo"] == "conflicto_clases" and RESOLVER_CONFLICTOS:
            if r["class_a"] == CLASE_GANADORA and r["class_b"] != CLASE_GANADORA:
                delete[lb] = "conflicto"
            elif r["class_b"] == CLASE_GANADORA and r["class_a"] != CLASE_GANADORA:
                delete[la] = "conflicto"
            # si ninguna caja es de CLASE_GANADORA, no se toca
    return delete

def detect_in_file(boxes):
    """Clasifica los pares problematicos de un archivo."""
    recs = []
    seen = {}
    for ln, cls, coords in boxes:
        key = (cls, coords)
        if key in seen:
            recs.append({"line_a": seen[key], "line_b": ln, "class_a": cls,
                         "class_b": cls, "box_a": coords, "box_b": coords,
                         "iou": 1.0, "tipo": "exacto"})
        else:
            seen[key] = ln
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            la, ca, xa = boxes[i]
            lb, cb, xb = boxes[j]
            if ca == cb and xa == xb:
                continue  # ya contado como exacto
            iou = iou_xywh(xa, xb)
            if iou < DUP_IOU_THR:
                continue
            tipo = "conflicto_clases" if ca != cb else "casi_misma_clase"
            recs.append({"line_a": la, "line_b": lb, "class_a": ca,
                         "class_b": cb, "box_a": xa, "box_b": xb,
                         "iou": round(iou, 3), "tipo": tipo})
    return recs

def visualizar_conflictos_gui(all_recs, root, names, outdir):
    import cv2
    import random
    import os
    import numpy as np

    conflictos = [r for r in all_recs if r["tipo"] == "conflicto_clases"]
    if not conflictos:
        print("[Visualizar] No hay conflictos de clases para visualizar.")
        return

    if VISUALIZAR_N is not None:
        conflictos = random.sample(conflictos, min(VISUALIZAR_N, len(conflictos)))

    out_dir_img = Path(outdir) / "conflictos"
    out_dir_img.mkdir(parents=True, exist_ok=True)

    # Detección simple para ver si tenemos entorno gráfico disponible
    has_gui = not (os.name == 'posix' and 'DISPLAY' not in os.environ)
    
    print(f"\n[Visualizar] Mostrando {len(conflictos)} conflictos...")
    if not has_gui:
        print(f"[Visualizar] Sin entorno gráfico. Guardando PNGs en {out_dir_img}")

    idx = 0
    while idx < len(conflictos):
        c = conflictos[idx]
        stem = Path(c["file"]).stem
        img_dir = Path(root) / c["split"] / "images"
        
        # Buscar la imagen original (probando extensiones comunes)
        img_path = None
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp",
                    ".JPG", ".JPEG", ".PNG"]:
            p = img_dir / (stem + ext)
            if p.exists():
                img_path = p
                break
                
        if not img_path:
            print(f"[aviso] No se encontró imagen para {c['file']}")
            idx += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            idx += 1
            continue

        h, w, _ = img.shape

        # Convertir YOLO (xc, yc, w, h) a coordenadas absolutas (x1, y1, x2, y2)
        def yolo_to_xyxy(box):
            xc, yc, bw, bh = box
            return (int((xc - bw/2) * w), int((yc - bh/2) * h)), \
                   (int((xc + bw/2) * w), int((yc + bh/2) * h))

        pt1_a, pt2_a = yolo_to_xyxy(c["box_a"])
        pt1_b, pt2_b = yolo_to_xyxy(c["box_b"])

        # Verde para la ganadora, Rojo para la que se borraría
        color_a = (0, 255, 0) if c["class_a"] == CLASE_GANADORA else (0, 0, 255)
        color_b = (0, 255, 0) if c["class_b"] == CLASE_GANADORA else (0, 0, 255)

        # Dibujar cajas en la imagen original
        cv2.rectangle(img, pt1_a, pt2_a, color_a, 2)
        cv2.putText(img, cname(c["class_a"], names), (pt1_a[0], max(20, pt1_a[1]-5)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_a, 2)

        cv2.rectangle(img, pt1_b, pt2_b, color_b, 2)
        cv2.putText(img, cname(c["class_b"], names), (pt1_b[0], pt2_b[1]+20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_b, 2)

        # Crear el Zoom (panel derecho)
        min_x = max(0, min(pt1_a[0], pt1_b[0]) - 50)
        min_y = max(0, min(pt1_a[1], pt1_b[1]) - 50)
        max_x = min(w, max(pt2_a[0], pt2_b[0]) + 50)
        max_y = min(h, max(pt2_a[1], pt2_b[1]) + 50)
        
        zoom = img[min_y:max_y, min_x:max_x]
        
        # Juntar panel izquierdo y derecho
        if zoom.size > 0:
            # Redimensionar el zoom para que tenga el mismo alto que la imagen original
            zoom_resized = cv2.resize(zoom, (img.shape[0], img.shape[0]))
            panel = np.hstack((img, zoom_resized))
        else:
            panel = img

        texto_info = f"[{idx+1}/{len(conflictos)}] {c['file']} | Ganador config: {cname(CLASE_GANADORA, names)}"
        cv2.putText(panel, texto_info, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Si no hay GUI, solo guardar y avanzar
        if not has_gui:
            out_name = out_dir_img / f"conflicto_{idx+1}_{stem}.png"
            cv2.imwrite(str(out_name), panel)
            idx += 1
            continue

        # Si hay GUI, mostrar interactivo
        cv2.imshow("Visualizar Conflictos (Izq: Original | Der: Zoom)", panel)
        key = cv2.waitKey(0) & 0xFF

        if key in [ord('q'), 27]: # 'q' o ESC
            break
        elif key in [81, ord('a'), ord('A')]: # Flecha izquierda (Linux) o letra 'a'
            idx = max(0, idx - 1)
        else: # Espacio, Enter, o Flecha derecha -> siguiente
            idx += 1

    if has_gui:
        cv2.destroyAllWindows()


def main():
    root = Path(DATASET_ROOT)
    if not root.is_dir():
        sys.exit(f"[error] no existe DATASET_ROOT: {root}")
    names = load_names(root, NAMES_FILE)

    # autodetecta splits: cualquier subcarpeta con labels/ (train/valid/test,
    # val, o nombres personalizados); si no hay, acepta root/labels directa
    order = {"train": 0, "valid": 1, "val": 1, "test": 2}
    splits = [d.name for d in sorted(root.iterdir(),
                                     key=lambda p: (order.get(p.name, 99), p.name))
              if d.is_dir() and (d / "labels").is_dir()]
    if not splits:
        if (root / "labels").is_dir():
            splits = [""]      # dataset de carpeta unica: root/labels
        else:
            sys.exit(f"[error] no hay subcarpetas con labels/ "
                     f"(ni labels/ directa) en {root}")

    limpiar = BORRAR_EXACTOS or BORRAR_CASI_DUPLICADOS or RESOLVER_CONFLICTOS

    all_recs = []
    n_files = n_files_mod = 0
    borrados = {"exacto": 0, "casi_duplicado": 0, "conflicto": 0}

    for split in splits:
        for txt in sorted((root / split / "labels").glob("*.txt")):
            n_files += 1
            all_lines, boxes = parse_file(txt)
            recs = detect_in_file(boxes)
            for r in recs:
                all_recs.append({"split": split, "file": txt.name, **r})
            if not (limpiar and recs):
                continue
            delete = plan_deletions(recs)
            if not delete:
                continue
            n_files_mod += 1
            for motivo in delete.values():
                borrados[motivo] += 1
            keep = [s for ln, s in all_lines if ln not in delete]
            txt.write_text("\n".join(keep) + ("\n" if keep else ""))

    line = "=" * 70
    print(f"{line}\nDUPLICADOS  (IoU >= {DUP_IOU_THR})  —  "
          f"{n_files} archivos en {root}\n{line}")

    df = pd.DataFrame(all_recs)
    if df.empty:
        print("[ok] no se detectaron duplicados ni conflictos.")
        return

    orden = ["exacto", "casi_misma_clase", "conflicto_clases"]
    filas = []
    for tipo in orden:
        g = df[df["tipo"] == tipo]
        if g.empty:
            continue
        if tipo == "conflicto_clases":
            pares = g.apply(lambda r: " vs ".join(sorted(
                [cname(r["class_a"], names), cname(r["class_b"], names)])), axis=1)
            det = "; ".join(f"{p}: {n}" for p, n in pares.value_counts().items())
        else:
            porclase = g["class_a"].map(lambda c: cname(c, names)).value_counts()
            det = "; ".join(f"{c}: {n}" for c, n in porclase.items())
        filas.append({"tipo": tipo, "cantidad": len(g), "detalle": det})
    filas.append({"tipo": "TOTAL", "cantidad": len(df), "detalle": ""})
    resumen = pd.DataFrame(filas)

    print("\nResumen:")
    print(resumen.to_string(index=False))

    if RUN_ANALISIS:
        outdir = Path(OUTDIR)
        if not outdir.is_absolute():
            outdir = Path(__file__).resolve().parent / outdir
        outdir.mkdir(parents=True, exist_ok=True)
        df.to_csv(outdir / "duplicados.csv", index=False)
        resumen.to_csv(outdir / "resumen_duplicados.csv", index=False)
        print(f"\nEscritos: {outdir/'duplicados.csv'}")
        print(f"          {outdir/'resumen_duplicados.csv'}")

    if VISUALIZAR_CONFLICTOS:
        outdir = Path(OUTDIR) if Path(OUTDIR).is_absolute() else Path(__file__).resolve().parent / OUTDIR
        visualizar_conflictos_gui(all_recs, root, names, outdir)
        print("\n[i] Limpieza abortada: VISUALIZAR_CONFLICTOS está activo. Ponlo en False para ejecutar el borrado.")
        return # Terminamos aquí para no borrar nada por accidente mientras visualizamos

    if limpiar:
        print(f"\n{line}\nLIMPIEZA EN SITIO (sin backup)\n{line}")
        print(f"Archivos modificados     : {n_files_mod}")
        if BORRAR_EXACTOS:
            print(f"Copias exactas borradas  : {borrados['exacto']}")
        if BORRAR_CASI_DUPLICADOS:
            print(f"Casi-duplicados borrados : {borrados['casi_duplicado']}")
        if RESOLVER_CONFLICTOS:
            print(f"Conflictos resueltos     : {borrados['conflicto']}  "
                  f"(se conservo la caja de {cname(CLASE_GANADORA, names)})")
        print("\n[i] Los CSVs de arriba reflejan el estado ANTES de la limpieza; "
              "vuelve a correr con todo en False para verificar que quedo limpio.")
    else:
        print("\n[i] Solo analisis: no se modifico ningun archivo. Para limpiar, "
              "activa BORRAR_EXACTOS / BORRAR_CASI_DUPLICADOS / RESOLVER_CONFLICTOS.")


if __name__ == "__main__":
    main()
