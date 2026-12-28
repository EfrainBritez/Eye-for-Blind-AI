"""Núcleo de inferencia de profundidad en GPU NVIDIA (autocontenido).

Copiado y adaptado de depth_camara_vivo.py (que no se modifica): preprocesar es
exactamente equivalente. El modelo corre en CUDA (fp16 por defecto) y el
postproceso se hace en la GPU. En CPU queda solo lo que hace OpenCV (JPEG,
resize, colormap). Los errores lanzan ErrorModelo en vez de terminar el proceso.
"""
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

MODELO_DEF = "depth-anything/Depth-Anything-V2-Small-hf"
COLORMAPS = ("inferno", "turbo", "magma", "jet")
MEAN_DEF = [0.485, 0.456, 0.406]
STD_DEF = [0.229, 0.224, 0.225]
DISPOSITIVOS = ("cuda", "cpu", "auto")
COMANDO_TORCH_CUDA = ("pip uninstall -y torch torchvision\n"
                      "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")


class ErrorModelo(Exception):
    """No se pudo cargar el modelo o procesar un frame."""


def _operacion_real():
    """Lanza kernels de verdad en la GPU (convolución y producto, fp32 y fp16).

    is_available() no basta: un torch antiguo con una GPU serie 50 (sm_120) da True y
    falla al ejecutar el primer kernel con «no kernel image is available».
    """
    for dtype in (torch.float32, torch.float16):
        x = torch.ones(1, 3, 16, 16, device="cuda", dtype=dtype)
        w = torch.ones(4, 3, 3, 3, device="cuda", dtype=dtype)
        y = torch.nn.functional.conv2d(x, w).flatten(1)
        float((y @ y.T).sum().item())
    torch.cuda.synchronize()


def cuda_utilizable():
    """(ok, motivo)."""
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() es False (torch sin CUDA, sin GPU NVIDIA o driver antiguo)"
        _operacion_real()
        return True, ""
    except Exception as e:  # noqa: BLE001
        detalle = str(e).splitlines()[0][:200] if str(e) else ""
        return False, f"falló una operación real en la GPU: {type(e).__name__}: {detalle}"


def elegir_dispositivo(pref="cuda"):
    """torch.device según la preferencia. Con «cuda» nunca cae a CPU en silencio."""
    if pref not in DISPOSITIVOS:
        raise ErrorModelo(f"dispositivo desconocido '{pref}' (usa {', '.join(DISPOSITIVOS)})")
    if pref == "cpu":
        return torch.device("cpu")
    ok, motivo = cuda_utilizable()
    if ok:
        return torch.device("cuda:0")
    if pref == "auto":
        print(f"AVISO: no se puede usar la GPU ({motivo}).\n"
              "AVISO: se usará la CPU, mucho más lenta.", file=sys.stderr, flush=True)
        return torch.device("cpu")
    raise ErrorModelo(
        "no se puede usar la GPU con CUDA.\n"
        f"  torch instalado: {torch.__version__} (CUDA de compilación: {torch.version.cuda or 'ninguna, es la versión CPU'})\n"
        f"  Motivo: {motivo}\n"
        "  Instala torch con CUDA 12.8 (necesario para la serie RTX 50, sm_120), dentro del venv:\n"
        f"    {COMANDO_TORCH_CUDA}\n"
        "  Comprueba también el driver con nvidia-smi y ejecuta: python verificar_cuda.py\n"
        "  (Para forzar la CPU a propósito: --dispositivo cpu)"
    )


def preparar_modelo(model, dispositivo, fp16=True):
    """Mueve el modelo al dispositivo en modo eval. fp16 solo se aplica en CUDA."""
    model = model.float().to(dispositivo).eval()
    if fp16 and torch.device(dispositivo).type == "cuda":
        model = model.half()
    return model


@dataclass
class ModeloCargado:
    model: object
    mean: np.ndarray
    std: np.ndarray
    dispositivo: torch.device
    fp16: bool

    def descripcion(self):
        """P. ej. «cuda:0 NVIDIA GeForce RTX 5060 fp16»."""
        prec = "fp16" if self.fp16 else "fp32"
        if self.dispositivo.type != "cuda":
            return f"{self.dispositivo} {prec}"
        return f"{self.dispositivo} {torch.cuda.get_device_name(self.dispositivo)} {prec}"


def cargar_modelo(modelo=MODELO_DEF, pesos_aleatorios=False, dispositivo="cuda", fp16=True):
    """Devuelve un ModeloCargado. Con pesos_aleatorios no usa internet.

    dispositivo: «cuda», «cpu», «auto» o un torch.device ya elegido.
    """
    if isinstance(dispositivo, str):
        dispositivo = elegir_dispositivo(dispositivo)  # antes de descargar nada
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
    fp16 = bool(fp16) and dispositivo.type == "cuda"
    if dispositivo.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = preparar_modelo(model, dispositivo, fp16)
    return ModeloCargado(model, np.array(mean, np.float32), np.array(std, np.float32), dispositivo, fp16)


def preprocesar(frame_bgr, size, mean, std):
    h, w = frame_bgr.shape[:2]
    s = size / min(h, w)
    nh = max(14, int(round(h * s / 14)) * 14)
    nw = max(14, int(round(w * s / 14)) * 14)
    x = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_CUBIC)
    x = (x.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous()


def a_dispositivo(model, x):
    """Pasa el tensor al dispositivo y precisión del modelo."""
    p = next(model.parameters())
    return x.to(device=p.device, dtype=p.dtype)


def inferir(model, x):
    """Profundidad (1, h', w') a la resolución del modelo, en el dispositivo del modelo."""
    with torch.inference_mode():
        return model(pixel_values=a_dispositivo(model, x)).predicted_depth


def sincronizar(t):
    """Espera a la GPU para que los tiempos medidos sean reales."""
    if t.device.type == "cuda":
        torch.cuda.synchronize(t.device)


class NormalizadorEMA:
    """Normaliza la profundidad a uint8 con percentiles 2/98 suavizados en el tiempo.

    El estado (lo, hi) se reinicia si cambia la forma del frame.
    aplicar() es la versión original en numpy (referencia); aplicar_tensor() la de GPU.
    """

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.lo = None
        self.hi = None
        self.forma = None

    def _actualizar(self, nlo, nhi, forma):
        if self.forma != forma:
            self.lo = self.hi = None
            self.forma = forma
        if self.lo is None:
            self.lo, self.hi = float(nlo), float(nhi)
        else:
            self.lo = (1 - self.alpha) * self.lo + self.alpha * float(nlo)
            self.hi = (1 - self.alpha) * self.hi + self.alpha * float(nhi)

    def aplicar(self, d):
        nlo, nhi = np.percentile(d, [2, 98])
        self._actualizar(nlo, nhi, d.shape)
        norm = np.clip((d - self.lo) / max(self.hi - self.lo, 1e-6), 0, 1)
        return (norm * 255).astype(np.uint8)

    def aplicar_tensor(self, d, forma):
        """d: tensor (1, h', w') del modelo. Devuelve uint8 (h, w) = forma, en el mismo dispositivo.

        Ojo: los percentiles se calculan a la resolución del modelo y no a la del frame
        como en depth_camara_vivo.py, así que (lo, hi) difieren levemente. torch.quantile
        admite hasta 16M elementos, muy por encima de estos tamaños.
        """
        forma = tuple(forma)
        d = d.float().reshape(1, 1, *d.shape[-2:])
        nlo, nhi = torch.quantile(d.reshape(-1), torch.tensor([0.02, 0.98], device=d.device)).tolist()
        self._actualizar(nlo, nhi, forma)
        norm = (d - self.lo) / max(self.hi - self.lo, 1e-6)
        # Interpolar y después recortar equivale a interpolar la profundidad y normalizar.
        norm = torch.nn.functional.interpolate(norm, size=forma, mode="bilinear", align_corners=False)
        return (norm.clamp(0, 1) * 255).to(torch.uint8)[0, 0]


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
    x = a_dispositivo(cfg["model"], x)  # la subida a la GPU cuenta en «pre»
    t2 = time.perf_counter()
    d = inferir(cfg["model"], x)
    sincronizar(d)
    t3 = time.perf_counter()
    estado.alpha = cfg["ema"]
    with torch.inference_mode():
        norm = estado.aplicar_tensor(d, (h, w)).cpu().numpy()  # solo baja el mapa uint8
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
