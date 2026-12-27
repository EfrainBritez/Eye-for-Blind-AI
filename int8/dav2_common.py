"""Utilidades comunes del benchmark FP32 vs INT8 de Depth Anything V2 Small (CPU)."""
import os
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
VIDEO_PATH = AQUI.parent / "sample_video.mp4"
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SIZES_DEFAULT = [196, 252, 308, 364, 518]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COLORMAP = cv2.COLORMAP_INFERNO


def set_threads(n=4):
    """Fija hilos (las variables de entorno deben fijarse antes de importar torch/ov en lo posible)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)
    import torch
    torch.set_num_threads(n)


def load_model(weights="random", seed=0):
    """Carga el modelo. 'random' = pesos aleatorios con semilla fija (igual que el notebook); 'hf' = pesos reales."""
    import torch
    from transformers import AutoModelForDepthEstimation, DepthAnythingConfig
    if weights == "hf":
        model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    else:
        torch.manual_seed(seed)
        cfg = DepthAnythingConfig()
        cfg.backbone_config.out_indices = [3, 6, 9, 12]
        cfg.backbone_config.out_features = ["stage3", "stage6", "stage9", "stage12"]
        model = AutoModelForDepthEstimation.from_config(cfg)
    return model.eval()


def preprocess(frame_bgr, size):
    import torch
    h, w = frame_bgr.shape[:2]
    s = size / min(h, w)
    nh = max(14, int(round(h * s / 14)) * 14); nw = max(14, int(round(w * s / 14)) * 14)
    x = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_CUBIC)
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous()


def postprocess(depth, out_hw, colormap=COLORMAP):
    import torch
    d = torch.nn.functional.interpolate(depth[None], size=out_hw, mode="bilinear", align_corners=False)[0, 0]
    d = d.numpy()
    d = (255 * (d - d.min()) / (d.max() - d.min() + 1e-6)).astype(np.uint8)
    return cv2.applyColorMap(d, colormap)


def read_frame(path, idx=0):
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read(); cap.release()
    assert ok, "no se pudo leer el frame"
    return f


def _total(video=VIDEO_PATH):
    cap = cv2.VideoCapture(str(video)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    return n


def indices_eval(n=8, video=VIDEO_PATH):
    """Mismos índices que el sweep del notebook."""
    return [int(i) for i in np.linspace(0, max(_total(video) - 2, 0), n)]


def indices_calib(n=32, video=VIDEO_PATH):
    """n índices distribuidos uniformemente que NO coinciden con los de evaluación."""
    ev = set(indices_eval(8, video))
    libres = [i for i in range(_total(video)) if i not in ev]
    pos = np.linspace(0, len(libres) - 1, min(n, len(libres))).round().astype(int)
    return [libres[p] for p in pos]


def frames_eval(n=8, video=VIDEO_PATH):
    return [read_frame(video, i) for i in indices_eval(n, video)]


def frames_calib(n=32, video=VIDEO_PATH):
    return [read_frame(video, i) for i in indices_calib(n, video)]


def quality_metrics(f, q):
    """Compara salida cruda FP32 (f) vs cuantizada (q); arrays de cualquier forma."""
    f = np.asarray(f, np.float64).ravel(); q = np.asarray(q, np.float64).ravel()
    mae_rel = float(np.abs(q - f).mean() / (np.abs(f).mean() + 1e-12))
    pear = float(np.corrcoef(f, q)[0, 1]) if f.std() > 0 and q.std() > 0 else float("nan")
    mm = lambda a: (a - a.min()) / (a.max() - a.min() + 1e-12)
    nf, nq = mm(f), mm(q)
    m = nf > 0.05
    absrel = float(np.mean(np.abs(nq[m] - nf[m]) / nf[m])) if m.any() else float("nan")
    ratio = np.maximum(nq[m] / nf[m], nf[m] / np.maximum(nq[m], 1e-12)) if m.any() else np.array([np.nan])
    delta1 = float(np.mean(ratio < 1.25))
    u_f = (255 * nf).astype(np.float64); u_q = (255 * nq).astype(np.float64)
    mse = np.mean((np.round(u_f) - np.round(u_q)) ** 2)
    psnr = float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else float("inf")
    return dict(mae_rel=mae_rel, pearson=pear, absrel=absrel, delta1=delta1, psnr=psnr)
