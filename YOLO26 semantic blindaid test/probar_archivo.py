#!/usr/bin/env python3
"""Pasa los dos modelos por una imagen, un video o una carpeta de imágenes (sin cámara ni red local).

Guarda en --salida las imágenes anotadas, detecciones.csv, semantica.csv y resumen.txt.
En modo api se espera --api-cada-ms entre llamadas (no se reutilizan detecciones) y se respeta --api-max.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

import argumentos
import modelos
import nucleo

EXT_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def leer_imagen(ruta):
    """cv2.imread falla en Windows con rutas no ASCII."""
    datos = np.fromfile(str(ruta), np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None
    if img is None:
        raise modelos.ErrorModelo(f"no se pudo leer la imagen: {ruta}")
    return img


def guardar_imagen(ruta, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise modelos.ErrorModelo(f"no se pudo codificar: {ruta}")
    buf.tofile(str(ruta))


def frames(entrada, cada):
    """Genera (archivo, número de frame, nombre de salida, imagen)."""
    if entrada.is_dir():
        rutas = sorted(r for r in entrada.iterdir() if r.suffix.lower() in EXT_IMAGEN)
        if not rutas:
            raise modelos.ErrorModelo(f"no hay imágenes en la carpeta: {entrada}")
    elif entrada.suffix.lower() in EXT_IMAGEN:
        rutas = [entrada]
    else:
        rutas = None
    if rutas is not None:
        for i, ruta in enumerate(rutas):
            if i % cada == 0:
                yield ruta.name, 0, f"{ruta.stem}_{ruta.suffix[1:]}.jpg", leer_imagen(ruta)
        return
    cap = cv2.VideoCapture(str(entrada))
    if not cap.isOpened():
        raise modelos.ErrorModelo(f"no se pudo abrir el video: {entrada}")
    try:
        n = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if n % cada == 0:
                yield entrada.name, n, f"{entrada.stem}_{n:06d}.jpg", img
            n += 1
    finally:
        cap.release()


def main(argv=None):
    p = argparse.ArgumentParser(description="Prueba los modelos sobre archivos.")
    p.add_argument("--entrada", required=True, help="imagen, video o carpeta de imágenes")
    p.add_argument("--salida", default="resultados", help="carpeta de salida (def. resultados)")
    p.add_argument("--cada", type=int, default=1, help="procesar 1 de cada N frames o imágenes (def. 1)")
    p.add_argument("--max-frames", type=int, default=None, help="máximo de frames a procesar")
    argumentos.agregar_args_modelo(p)
    a = p.parse_args(argv)
    err = argumentos.validar_args_modelo(a)
    if err:
        p.error(err)
    if a.cada < 1 or (a.max_frames is not None and a.max_frames < 1):
        p.error("--cada y --max-frames deben ser al menos 1.")
    entrada, salida = Path(a.entrada), Path(a.salida)
    if not entrada.exists():
        print(f"ERROR: no existe la entrada: {entrada}", file=sys.stderr)
        return 1

    tiempos = {"sem": [], "blind": [], "inf": [], "dibujo": []}
    avisos = {}
    procesados = 0
    try:
        dispositivo, semantico, blindaid = argumentos.cargar_modelos(a, reusar_api=False)
        if blindaid.nombre_modo == "api":
            print(f"MODO API: las imágenes se envían a Roboflow (máximo {a.api_max}).")
        argumentos.calentar(semantico, blindaid, a.imgsz, veces=1)
        cfg = {"capa_sem": True, "capa_blind": blindaid.nombre_modo != "no", "alfa": a.alfa,
               "conf": a.conf, "imgsz": a.imgsz}
        salida.mkdir(parents=True, exist_ok=True)
        with open(salida / "detecciones.csv", "w", newline="", encoding="utf-8") as fd, \
                open(salida / "semantica.csv", "w", newline="", encoding="utf-8") as fs:
            csv_det, csv_sem = csv.writer(fd), csv.writer(fs)
            csv_det.writerow(["archivo", "frame", "clase", "conf", "x1", "y1", "x2", "y2"])
            csv_sem.writerow(["archivo", "frame", "clase", "porcentaje"])
            for archivo, num, nombre, img in frames(entrada, a.cada):
                anotada, m = nucleo.procesar_imagen(img, semantico, blindaid, cfg)
                guardar_imagen(salida / nombre, anotada)
                for d in m["detecciones"]:
                    csv_det.writerow([archivo, num, d["clase"], d["conf"], *d["caja"]])
                for clase, pct in m["semantica"].items():
                    csv_sem.writerow([archivo, num, clase, pct])
                for k in tiempos:
                    tiempos[k].append(m[k])
                if "aviso" in m:
                    if m["aviso"] not in avisos:
                        print(f"AVISO ({archivo}, frame {num}): {m['aviso']}", file=sys.stderr)
                    avisos[m["aviso"]] = avisos.get(m["aviso"], 0) + 1
                procesados += 1
                if procesados % 20 == 0:
                    print(f"  {procesados} procesados ...")
                if a.max_frames and procesados >= a.max_frames:
                    break
    except modelos.ErrorModelo as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not procesados:
        print("ERROR: no se procesó ningún frame.", file=sys.stderr)
        return 1

    lineas = [f"Entrada: {entrada}", f"Frames procesados: {procesados}",
              f"Dispositivo: {dispositivo}   imgsz: {a.imgsz}   blind_aid: {blindaid.nombre_modo}"]
    for k, v in tiempos.items():
        lineas.append(f"{k:7s}: media {np.mean(v):7.1f} ms   p95 {np.percentile(v, 95):7.1f} ms")
    if blindaid.nombre_modo == "api":
        lineas.append(f"Imágenes enviadas a Roboflow: {blindaid.enviadas} (el tiempo «blind» incluye la espera)")
    for aviso, n in avisos.items():
        lineas.append(f"Aviso en {n} frame(s): {aviso}")
    (salida / "resumen.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))
    print(f"Resultados en: {salida.resolve()}")
    return 1 if avisos else 0


if __name__ == "__main__":
    sys.exit(main())
