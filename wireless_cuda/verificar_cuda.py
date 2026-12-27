#!/usr/bin/env python3
"""Comprueba que la GPU funciona con torch y mide la latencia del modelo (fp16 y fp32).

Sale con código distinto de 0 si algo falla.
"""
import argparse
import sys
import time

import nucleo

torch = nucleo.torch
TAMANOS = (252, 392, 518)


def medir(modelo, size, repeticiones=30, calentamiento=5, forma=(360, 640)):
    """(media, p95) en ms de la inferencia del modelo, sincronizando la GPU en cada medida."""
    frame = nucleo.np.random.default_rng(0).integers(0, 255, (*forma, 3), dtype=nucleo.np.uint8)
    x = nucleo.a_dispositivo(modelo.model, nucleo.preprocesar(frame, size, modelo.mean, modelo.std))
    tiempos = []
    for i in range(calentamiento + repeticiones):
        nucleo.sincronizar(x)
        t0 = time.perf_counter()
        d = nucleo.inferir(modelo.model, x)
        nucleo.sincronizar(d)
        if i >= calentamiento:
            tiempos.append((time.perf_counter() - t0) * 1000)
    return float(nucleo.np.mean(tiempos)), float(nucleo.np.percentile(tiempos, 95))


def main(argv=None):
    p = argparse.ArgumentParser(description="Verifica CUDA y mide la latencia de Depth Anything V2.")
    p.add_argument("--modelo", default=nucleo.MODELO_DEF, help="id de Hugging Face o ruta local del modelo")
    p.add_argument("--pesos-aleatorios", action="store_true", help="no descargar pesos (la velocidad es la misma)")
    p.add_argument("--repeticiones", type=int, default=30, help="medidas por configuración (def. 30)")
    a = p.parse_args(argv)
    if a.repeticiones < 1:
        p.error("--repeticiones debe ser al menos 1")

    print(f"torch            : {torch.__version__}")
    print(f"CUDA de torch    : {torch.version.cuda or 'ninguna (versión CPU)'}")
    try:
        disponible = torch.cuda.is_available()
        print(f"is_available()   : {disponible}")
        if disponible:
            props = torch.cuda.get_device_properties(0)
            print(f"GPU              : {props.name} (sm_{props.major}{props.minor})")
            print(f"VRAM             : {props.total_memory / 1024**3:.1f} GB")
            arch = torch.cuda.get_arch_list()
            print(f"arch_list        : {' '.join(arch)}")
            print(f"incluye sm_120   : {'sí' if 'sm_120' in arch else 'NO (no sirve para la serie RTX 50)'}")
        dispositivo = nucleo.elegir_dispositivo("cuda")
        print("Operación real   : correcta")
        for fp16 in (True, False):
            modelo = nucleo.cargar_modelo(a.modelo, a.pesos_aleatorios, dispositivo, fp16)
            prec = "fp16" if fp16 else "fp32"
            for size in TAMANOS:
                torch.cuda.reset_peak_memory_stats(dispositivo)
                media, p95 = medir(modelo, size, a.repeticiones)
                pico = torch.cuda.max_memory_allocated(dispositivo) / 1024**2
                print(f"{prec} input-size {size}: media {media:6.1f} ms   p95 {p95:6.1f} ms   VRAM pico {pico:.0f} MB")
            del modelo
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        print(f"\nFALLO: {e if isinstance(e, nucleo.ErrorModelo) else f'{type(e).__name__}: {e}'}", file=sys.stderr)
        return 1
    print("\nMedidas solo del modelo (frame 640x360); no incluyen JPEG, red ni celular.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
