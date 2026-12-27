"""Núcleo de inferencia de profundidad (autocontenido).

Copiado y adaptado de depth_camara_vivo.py (que no se modifica): las funciones
preprocesar/inferir y la normalización EMA son equivalentes. Aquí los errores
lanzan ErrorModelo en vez de terminar el proceso con sys.exit.
"""
import time

import cv2
import numpy as np
import torch

MODELO_DEF = "depth-anything/Depth-Anything-V2-Small-hf"
COLORMAPS = ("inferno", "turbo", "magma", "jet")
MEAN_DEF = [0.485, 0.456, 0.406]
STD_DEF = [0.229, 0.224, 0.225]


class ErrorModelo(Exception):
    """No se pudo cargar el modelo o procesar un frame."""


def cargar_modelo(modelo=MODELO_DEF, pesos_aleatorios=False):
    """Devuelve (model, mean, std). Con pesos_aleatorios no usa internet."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DepthAnythingConfig
    mean, std = MEAN_DEF, STD_DEF
    if pesos_aleatorios:
        cfg = DepthAnythingConfig()
        cfg.backbone_config.out_indices = [3, 6, 9, 12]
        cfg.backbone_config.out_features = ["stage3", "stage6", "stage9", "stage12"]
        model = AutoModelForDepthEstimation.from_config(cfg)
    else:
        try:
            model = AutoModelForDepthEstimation.from_pretrained(modelo)
        except Exception as e:  # noqa: BLE001
            detalle = str(e).splitlines()[0][:200] if str(e) else ""
            raise ErrorModelo(
                f"no se pudieron descargar/cargar los pesos de '{modelo}'.\n"
                f"  Detalle: {type(e).__name__}: {detalle}\n"
                "  Sugerencias: revisa tu conexión a internet, usa una ruta local con --modelo, "
                "o usa --pesos-aleatorios solo para probar."
            ) from e
        try:
            proc = AutoImageProcessor.from_pretrained(modelo)
            mean, std = list(proc.image_mean), list(proc.image_std)
        except Exception:  # noqa: BLE001
            pass  # se usan los valores ImageNet por defecto
    model.eval()
    return model, np.array(mean, np.float32), np.array(std, np.float32)


def preprocesar(frame_bgr, size, mean, std):
    h, w = frame_bgr.shape[:2]
    s = size / min(h, w)
    nh = max(14, int(round(h * s / 14)) * 14)
    nw = max(14, int(round(w * s / 14)) * 14)
    x = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_CUBIC)
    x = (x.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous()


def inferir(model, x):
    with torch.inference_mode():
        return model(pixel_values=x).predicted_depth


class NormalizadorEMA:
    """Normaliza la profundidad a uint8 con percentiles 2/98 suavizados en el tiempo.

    El estado (lo, hi) se reinicia si cambia la forma del frame.
    """

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.lo = None
        self.hi = None
        self.forma = None

    def aplicar(self, d):
        if self.forma != d.shape:
            self.lo = self.hi = None
            self.forma = d.shape
        nlo, nhi = np.percentile(d, [2, 98])
        if self.lo is None:
            self.lo, self.hi = float(nlo), float(nhi)
        else:
            self.lo = (1 - self.alpha) * self.lo + self.alpha * float(nlo)
            self.hi = (1 - self.alpha) * self.hi + self.alpha * float(nhi)
        norm = np.clip((d - self.lo) / max(self.hi - self.lo, 1e-6), 0, 1)
        return (norm * 255).astype(np.uint8)


def procesar_frame(jpeg_bytes, estado, cfg):
    """JPEG de entrada -> (JPEG de profundidad coloreada, tiempos en ms).

    estado: NormalizadorEMA de la conexión. cfg: dict con model, mean, std,
    input_size, colormap, ema, calidad_jpeg.
    """
    t0 = time.perf_counter()
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ErrorModelo("JPEG no válido")
    h, w = frame.shape[:2]
    t1 = time.perf_counter()
    x = preprocesar(frame, cfg["input_size"], cfg["mean"], cfg["std"])
    t2 = time.perf_counter()
    d = inferir(cfg["model"], x)
    t3 = time.perf_counter()
    d = torch.nn.functional.interpolate(d.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)
    d = d[0, 0].float().numpy()
    estado.alpha = cfg["ema"]
    norm = estado.aplicar(d)
    mapa = cv2.applyColorMap(norm, getattr(cv2, f"COLORMAP_{cfg['colormap'].upper()}"))
    t4 = time.perf_counter()
    ok, buf = cv2.imencode(".jpg", mapa, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["calidad_jpeg"])])
    if not ok:
        raise ErrorModelo("no se pudo codificar el JPEG de salida")
    t5 = time.perf_counter()
    tiempos = {
        "decod": (t1 - t0) * 1000,
        "pre": (t2 - t1) * 1000,
        "inf": (t3 - t2) * 1000,
        "post": (t4 - t3) * 1000,
        "cod": (t5 - t4) * 1000,
        "w": w,
        "h": h,
    }
    return buf.tobytes(), tiempos
