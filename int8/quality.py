"""Calidad de las variantes cuantizadas frente a torch FP32 (salida cruda predicted_depth, 8 frames de eval).

Uso: python quality.py --weights random [--sizes ...]
Con --weights hf regenera los modelos con pesos reales (export_models) y guarda results/side_by_side_<size>.png.
"""
import argparse, os, subprocess, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import cv2
import numpy as np
import pandas as pd
import torch

from bench import construir
from dav2_common import (AQUI, SIZES_DEFAULT, frames_eval, load_model, postprocess, preprocess, quality_metrics,
                         set_threads)

VARS = ["torch_dyn_int8", "ort_fp32", "ort_dyn_int8", "ort_qdq_int8", "ov_fp32", "ov_int8"]


def etiqueta(img, txt):
    img = img.copy()
    cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="random", choices=["random", "hf"])
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES_DEFAULT)
    ap.add_argument("--models", default=str(AQUI / "models"))
    ap.add_argument("--regenerar", action="store_true", help="forzar exportación (por defecto solo con --weights hf)")
    a = ap.parse_args()
    set_threads(4)
    if a.weights == "hf" or a.regenerar:
        # modelos con pesos reales: se exportan aquí mismo (requiere acceso a Hugging Face)
        subprocess.check_call([sys.executable, str(AQUI / "export_models.py"), "--sizes", *map(str, a.sizes),
                               "--weights", a.weights, "--out", a.models, "--force"])
    model = load_model(a.weights, seed=0)
    frames = frames_eval(8)
    res = AQUI / "results"; res.mkdir(exist_ok=True)
    filas = []
    for s in a.sizes:
        d = Path(a.models) / a.weights / str(s)
        xs = [preprocess(f, s) for f in frames]
        with torch.inference_mode():
            ref = [model(pixel_values=x).predicted_depth.numpy() for x in xs]
        std_ref = float(np.mean([r.std() for r in ref])); rel = std_ref / (np.mean([np.abs(r).mean() for r in ref]) + 1e-12)
        aviso = "salida FP32 casi constante: métricas poco informativas" if rel < 1e-2 else ""
        if aviso: print(f"AVISO {s}: {aviso} (std={std_ref:.3e}, std/|media|={rel:.2e})")
        salidas = {}
        for v in VARS:
            try:
                fn = construir(v, model, d, s, xs[0])
                outs = [fn(x).numpy() for x in xs]
                ms = [quality_metrics(r, o) for r, o in zip(ref, outs)]
                m = {k: float(np.nanmean([q[k] for q in ms])) for k in ms[0]}
                filas.append(dict(size=s, variante=v, **m, std_fp32=std_ref, aviso=aviso, error=""))
                salidas[v] = outs[-1]
                print(f"{s} {v}: " + " ".join(f"{k}={x:.4g}" for k, x in m.items()), flush=True)
            except Exception as e:
                filas.append(dict(size=s, variante=v, std_fp32=std_ref, aviso=aviso, error=repr(e)[:300]))
                print(f"{s} {v}: FALLO {e}", flush=True)
        if a.weights == "hf":
            fr = frames[-1]; hw = fr.shape[:2]
            def vis(depth):
                return postprocess(torch.from_numpy(depth), hw)
            pan = [etiqueta(fr, "original"), etiqueta(vis(ref[-1]), "FP32 torch")]
            pan += [etiqueta(vis(salidas[v]), v) for v in VARS if v in salidas and v not in ("ort_fp32", "ov_fp32")]
            pan = [cv2.resize(p, (320, int(320 * hw[0] / hw[1]))) for p in pan]
            filas_img = [np.hstack(pan[i:i + 3] + [np.zeros_like(pan[0])] * (3 - len(pan[i:i + 3]))) for i in range(0, len(pan), 3)]
            cv2.imwrite(str(res / f"side_by_side_{s}.png"), np.vstack(filas_img))
    df = pd.DataFrame(filas)
    df.round(6).to_csv(res / f"quality_{a.weights}.csv", index=False)
    print("->", res / f"quality_{a.weights}.csv")


if __name__ == "__main__":
    main()
