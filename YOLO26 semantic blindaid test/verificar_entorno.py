#!/usr/bin/env python3
"""Comprueba Python, torch/CUDA, ultralytics y la clave; carga los dos modelos y mide su latencia.

Sale con código distinto de 0 si algo falla. En modo api no envía nada salvo con --probar-api
(una sola llamada).
"""
import argparse
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np

import argumentos
import modelos


def version_de(paquete):
    try:
        return version(paquete)
    except PackageNotFoundError:
        return "NO instalado"


def medir(funcion, repeticiones, calentamiento=5):
    """(media, p95) en ms. Los resultados bajan a CPU, así que la GPU queda sincronizada."""
    tiempos = []
    for i in range(calentamiento + repeticiones):
        t0 = time.perf_counter()
        funcion()
        if i >= calentamiento:
            tiempos.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(tiempos)), float(np.percentile(tiempos, 95))


def info_torch():
    try:
        import torch
    except ImportError:
        print("torch            : NO instalado")
        return
    print(f"torch            : {torch.__version__}")
    print(f"CUDA de torch    : {torch.version.cuda or 'ninguna (versión CPU)'}")
    disponible = torch.cuda.is_available()
    print(f"is_available()   : {disponible}")
    if disponible:
        props = torch.cuda.get_device_properties(0)
        print(f"GPU              : {props.name} (sm_{props.major}{props.minor})")
        print(f"VRAM             : {props.total_memory / 1024**3:.1f} GB")
        arch = torch.cuda.get_arch_list()
        print(f"incluye sm_120   : {'sí' if 'sm_120' in arch else 'NO (no sirve para la serie RTX 50)'}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Verifica el entorno y mide los dos modelos.")
    argumentos.agregar_args_modelo(p)
    p.add_argument("--repeticiones", type=int, default=30, help="medidas por modelo (def. 30)")
    p.add_argument("--probar-api", action="store_true",
                   help="en modo api, hacer UNA llamada real (envía una imagen sintética y gasta créditos)")
    a = p.parse_args(argv)
    err = argumentos.validar_args_modelo(a)
    if err:
        p.error(err)
    if a.repeticiones < 1:
        p.error("--repeticiones debe ser al menos 1")

    print(f"Python           : {platform.python_version()} ({platform.system()} {platform.machine()})")
    try:
        info_torch()
        print(f"ultralytics      : {version_de('ultralytics')}")
        print(f"inference-models : {version_de('inference-models')}")
        print(f"{modelos.VARIABLE_CLAVE} : {'sí' if modelos.clave_roboflow() else 'no'}")
        dispositivo, semantico, blindaid = argumentos.cargar_modelos(a, reusar_api=False)
        print(f"dispositivo      : {modelos.describir_dispositivo(dispositivo, not a.sin_fp16 and dispositivo != 'cpu')}")
        print(f"blind_aid (modo) : {blindaid.nombre_modo} ({len(blindaid.clases)} clases)")
        img = np.random.default_rng(0).integers(0, 255, (720, 960, 3), dtype=np.uint8)
        media, p95 = medir(lambda: semantico.segmentar(img, imgsz=a.imgsz), a.repeticiones)
        print(f"semántica imgsz {a.imgsz}: media {media:6.1f} ms   p95 {p95:6.1f} ms")
        if blindaid.nombre_modo in ("roboflow", "archivo"):
            media, p95 = medir(lambda: blindaid.detectar(img, a.conf), a.repeticiones)
            print(f"blind_aid            : media {media:6.1f} ms   p95 {p95:6.1f} ms")
        elif blindaid.nombre_modo == "api":
            if a.probar_api:
                t0 = time.perf_counter()
                blindaid.detectar(img, a.conf)
                print(f"blind_aid (API)      : una llamada correcta en {(time.perf_counter() - t0) * 1000:.0f} ms")
            else:
                print("blind_aid (API)      : no probada (añade --probar-api para hacer una llamada)")
    except Exception as e:  # noqa: BLE001
        detalle = str(e) if isinstance(e, modelos.ErrorModelo) else f"{type(e).__name__}: {e}"
        print(f"\nFALLO: {modelos.limpiar_clave(detalle)}", file=sys.stderr)
        return 1
    print("\nMedidas con una imagen sintética de 960x720; no incluyen JPEG, red ni celular.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
