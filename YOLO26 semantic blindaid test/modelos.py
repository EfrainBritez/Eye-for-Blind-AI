"""Carga y uso de los dos modelos: YOLO26 semántico (Cityscapes) y blind_aid_yolov8n (detección).

Las importaciones pesadas (torch, ultralytics, inference_models) se hacen dentro de funciones
y constructores, para que las pruebas usen modelos falsos sin instalarlos. Los errores lanzan
ErrorModelo. La clave de Roboflow se lee SOLO de la variable de entorno ROBOFLOW_API_KEY y
nunca se imprime ni se incluye en mensajes de error.
"""
import base64
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DIR = Path(__file__).resolve().parent
VARIABLE_CLAVE = "ROBOFLOW_API_KEY"
BLINDAID_ID = "blind_aid_yolov8n-o7fs2/7"
URL_API = "https://serverless.roboflow.com/"
MODOS_BLINDAID = ("auto", "roboflow", "archivo", "api", "no")
DISPOSITIVOS = ("cuda", "cpu", "auto")
COMANDO_TORCH_CUDA = ("pip uninstall -y torch torchvision\n"
                      "    pip install \"torch>=2.9,<2.16\" torchvision --index-url https://download.pytorch.org/whl/cu128")
# Las 28 clases publicadas por Roboflow (el modo api no las puede consultar al cargar).
CLASES_BLINDAID = (
    "car", "bus", "chair", "bike", "traffic light", "tree", "train", "bench", "sports ball", "fire hydrant",
    "pole", "person", "gate", "curb", "downstair", "elevator", "escalator", "handrail",
    "left-turn tactile paving", "right-turn tactile paving", "road block", "stairs", "steel barrier",
    "stone block", "stop tactile paving", "straight tactile paving", "upstair", "zebra crossing",
)


class ErrorModelo(Exception):
    """No se pudo cargar un modelo o procesar un frame."""


def clave_roboflow():
    return os.environ.get(VARIABLE_CLAVE, "").strip()


def limpiar_clave(texto):
    """Quita la clave de un texto antes de mostrarlo."""
    texto = str(texto)
    clave = clave_roboflow()
    return texto.replace(clave, "***") if clave else texto


def _resumen(e):
    """«Tipo: primera línea» de una excepción, sin la clave."""
    lineas = limpiar_clave(e).splitlines()
    return f"{type(e).__name__}: {lineas[0][:200] if lineas else ''}"


# ---------- dispositivo ----------
def _operacion_real(torch):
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


def cuda_utilizable(torch):
    """(ok, motivo)."""
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() es False (torch sin CUDA, sin GPU NVIDIA o driver antiguo)"
        _operacion_real(torch)
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"falló una operación real en la GPU: {_resumen(e)}"


def elegir_dispositivo(pref="cuda"):
    """«cuda:0» o «cpu» según la preferencia. Con «cuda» nunca cae a CPU en silencio."""
    if pref not in DISPOSITIVOS:
        raise ErrorModelo(f"dispositivo desconocido '{pref}' (usa {', '.join(DISPOSITIVOS)})")
    if pref == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as e:
        raise ErrorModelo(f"torch no está instalado. Dentro del venv:\n    {COMANDO_TORCH_CUDA}") from e
    ok, motivo = cuda_utilizable(torch)
    if ok:
        return "cuda:0"
    if pref == "auto":
        print(f"AVISO: no se puede usar la GPU ({motivo}).\n"
              "AVISO: se usará la CPU, mucho más lenta.", file=sys.stderr, flush=True)
        return "cpu"
    raise ErrorModelo(
        "no se puede usar la GPU con CUDA.\n"
        f"  torch instalado: {torch.__version__} (CUDA de compilación: {torch.version.cuda or 'ninguna, es la versión CPU'})\n"
        f"  Motivo: {motivo}\n"
        "  Instala torch con CUDA 12.8 (necesario para la serie RTX 50, sm_120), dentro del venv:\n"
        f"    {COMANDO_TORCH_CUDA}\n"
        "  Comprueba también el driver con nvidia-smi y ejecuta: python verificar_entorno.py\n"
        "  (Para forzar la CPU a propósito: --dispositivo cpu)"
    )


def describir_dispositivo(dispositivo, fp16):
    """P. ej. «cuda:0 NVIDIA GeForce RTX 5060 fp16»."""
    prec = "fp16" if fp16 else "fp32"
    if not dispositivo.startswith("cuda"):
        return f"{dispositivo} {prec}"
    import torch
    return f"{dispositivo} {torch.cuda.get_device_name(dispositivo)} {prec}"


def vaciar_cache_gpu():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def es_sin_memoria(e):
    return type(e).__name__ == "OutOfMemoryError"


@dataclass
class Deteccion:
    clase: str
    conf: float
    caja: tuple  # (x1, y1, x2, y2) en píxeles de la imagen, enteros


def _a_detecciones(xyxy, ids, confs, nombres):
    salida = []
    for caja, i, c in zip(xyxy, ids, confs):
        i = int(i)
        try:
            nombre = nombres[i]
        except (KeyError, IndexError):
            nombre = str(i)
        salida.append(Deteccion(str(nombre), float(c), tuple(int(round(float(v))) for v in caja)))
    return salida


# ---------- semántica ----------
class Semantico:
    """YOLO26 semántico entrenado en Cityscapes (19 clases)."""

    def __init__(self, ruta, dispositivo="cuda:0", fp16=True, imgsz=1024):
        ruta = Path(ruta)
        self.dispositivo = dispositivo
        self.fp16 = bool(fp16) and dispositivo.startswith("cuda")
        self.imgsz = imgsz
        try:
            from ultralytics import YOLO
            ruta.parent.mkdir(parents=True, exist_ok=True)
            self.model = YOLO(str(ruta))  # si no existe, ultralytics lo descarga a esa ruta
        except Exception as e:  # noqa: BLE001
            raise ErrorModelo(
                f"no se pudo cargar el modelo semántico '{ruta}'.\n  Detalle: {_resumen(e)}\n"
                "  Sugerencias: instala requirements.txt y revisa tu conexión a internet (la primera vez se descarga)."
            ) from e
        self.nombres = dict(self.model.names)

    def segmentar(self, bgr, imgsz=None):
        """Máscara uint8 (H, W) con el índice de clase por píxel; 255 = ignorar."""
        r = self.model.predict(bgr, imgsz=imgsz or self.imgsz, device=self.dispositivo,
                               quantize=16 if self.fp16 else None, verbose=False)[0]
        if r.semantic_mask is None:
            raise ErrorModelo("el modelo no devolvió máscara semántica: ¿los pesos son de un modelo «-sem»?")
        return r.semantic_mask.data.cpu().numpy().astype(np.uint8)


# ---------- blind_aid ----------
class BlindAid:
    """Base común. detectar(bgr, conf, cliente) -> list[Deteccion]."""

    nombre_modo = "no"
    clases = ()
    edad_ms = None  # antigüedad de las detecciones devueltas (solo modo api)
    agotada = False  # tope de imágenes alcanzado (solo modo api)

    def detectar(self, bgr, conf, cliente=None):
        raise NotImplementedError

    def olvidar(self, cliente):
        """Borra lo que se guarde de un cliente desconectado."""


class BlindAidNulo(BlindAid):
    def detectar(self, bgr, conf, cliente=None):
        return []


class BlindAidRoboflow(BlindAid):
    """Modelo de Roboflow ejecutado en el PC con «inference-models». Las imágenes no salen del PC."""

    nombre_modo = "roboflow"

    def __init__(self, id_modelo=BLINDAID_ID, dispositivo="cuda:0", carpeta=DIR / "pesos" / "roboflow"):
        clave = clave_roboflow()
        if not clave:
            raise ErrorModelo(f"el modo «roboflow» necesita la variable de entorno {VARIABLE_CLAVE}.")
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        os.environ["INFERENCE_HOME"] = str(carpeta)  # antes de importar inference_models
        try:
            from inference_models import AutoModel
        except ImportError as e:
            raise ErrorModelo(
                f"no se pudo importar inference_models ({_resumen(e)}).\n"
                "  Instálalo con: pip install -r requirements-roboflow.txt\n"
                "  O usa --blindaid archivo, --blindaid api o --blindaid no."
            ) from None
        try:
            self.model = AutoModel.from_pretrained(id_modelo, api_key=clave,
                                                   device="cuda:0" if dispositivo.startswith("cuda") else "cpu")
            self.clases = list(self.model.class_names)
        except Exception as e:  # noqa: BLE001
            if getattr(e, "winerror", None) == 1314 or "WinError 1314" in str(e):
                raise ErrorModelo(
                    "Windows no permitió crear un enlace simbólico (WinError 1314).\n"
                    "  Activa el «Modo de desarrollador»: Configuración → Sistema → Para desarrolladores → "
                    "Modo de desarrollador, y vuelve a ejecutar."
                ) from None
            raise ErrorModelo(
                f"no se pudo cargar '{id_modelo}' desde Roboflow.\n  Detalle: {_resumen(e)}\n"
                "  Revisa la clave, la conexión a internet y el id del modelo."
            ) from None

    def detectar(self, bgr, conf, cliente=None):
        det = self.model(bgr, input_color_format="bgr", confidence=conf)[0]
        return _a_detecciones(det.xyxy.cpu().numpy(), det.class_id.cpu().numpy(),
                              det.confidence.cpu().numpy(), self.clases)


class BlindAidArchivo(BlindAid):
    """Pesos propios (.pt/.onnx) compatibles con ultralytics, p. ej. reentrenados con el dataset."""

    nombre_modo = "archivo"

    def __init__(self, ruta, dispositivo="cuda:0", fp16=True):
        ruta = Path(ruta)
        if not ruta.is_file():
            raise ErrorModelo(f"no existe el archivo de pesos de blind_aid: {ruta} (indica --pesos-blindaid).")
        self.dispositivo = dispositivo
        # fp16 solo con .pt: un .onnx exportado en fp32 no admite entrada fp16.
        self.fp16 = bool(fp16) and dispositivo.startswith("cuda") and ruta.suffix.lower() == ".pt"
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(ruta), task="detect")
            self.clases = list(self.model.names.values())
        except Exception as e:  # noqa: BLE001
            raise ErrorModelo(f"no se pudieron cargar los pesos '{ruta}'.\n  Detalle: {_resumen(e)}") from e

    def detectar(self, bgr, conf, cliente=None):
        r = self.model.predict(bgr, conf=conf, device=self.dispositivo,
                               quantize=16 if self.fp16 else None, verbose=False)[0]
        return _a_detecciones(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy(), self.model.names)


class BlindAidApi(BlindAid):
    """API alojada de Roboflow. ENVÍA cada imagen a sus servidores y gasta créditos.

    Entre dos llamadas pasan al menos cada_ms. Con reusar=True (servidor) se devuelven mientras
    tanto las últimas detecciones de ESE cliente; con reusar=False (archivos) se espera.
    """

    nombre_modo = "api"
    clases = CLASES_BLINDAID

    def __init__(self, id_modelo=BLINDAID_ID, cada_ms=1000, maximo=200, reusar=True,
                 reloj=time.monotonic, dormir=time.sleep):
        if not clave_roboflow():
            raise ErrorModelo(f"el modo «api» necesita la variable de entorno {VARIABLE_CLAVE}.")
        self.url = URL_API + id_modelo
        self.cada_ms = cada_ms
        self.maximo = maximo
        self.reusar = reusar
        self.enviadas = 0
        self.edad_ms = None
        self._reloj = reloj
        self._dormir = dormir
        self._ultima_llamada = None
        self._cache = {}  # cliente -> (t, forma, detecciones, mensaje de error o None)

    @property
    def agotada(self):
        return self.enviadas >= self.maximo

    def olvidar(self, cliente):
        self._cache.pop(cliente, None)

    def detectar(self, bgr, conf, cliente=None):
        self.edad_ms = None
        if self.agotada:
            return []  # no se muestran detecciones cada vez más viejas
        if self._ultima_llamada is not None:
            falta = self.cada_ms / 1000 - (self._reloj() - self._ultima_llamada)
            if falta > 0:
                if self.reusar:
                    return self._de_cache(bgr, conf, cliente)
                self._dormir(falta)
        ahora = self._ultima_llamada = self._reloj()
        self.enviadas += 1
        try:
            dets = self._llamar(bgr, conf)
        except ErrorModelo as e:
            self._cache[cliente] = (ahora, bgr.shape[:2], [], str(e))
            raise
        self._cache[cliente] = (ahora, bgr.shape[:2], dets, None)
        self.edad_ms = 0.0
        return dets

    def _de_cache(self, bgr, conf, cliente):
        guardado = self._cache.get(cliente)
        if guardado is None:
            return []
        t, forma, dets, fallo = guardado
        if fallo:
            raise ErrorModelo(fallo)
        if forma != bgr.shape[:2]:  # cambió el tamaño (rotación): las cajas ya no sirven
            return []
        self.edad_ms = (self._reloj() - t) * 1000
        return [d for d in dets if d.conf >= conf]

    def _llamar(self, bgr, conf):
        import requests
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ErrorModelo("no se pudo codificar la imagen para la API")
        try:
            r = requests.post(self.url, params={"confidence": conf},
                              headers={"Authorization": f"Bearer {clave_roboflow()}",
                                       "Content-Type": "application/x-www-form-urlencoded"},
                              data=base64.b64encode(buf.tobytes()), timeout=10)
        except Exception as e:  # noqa: BLE001
            # «from None»: el traceback original podría contener la clave.
            raise ErrorModelo(f"API de Roboflow: error de red ({type(e).__name__}). Revisa tu conexión.") from None
        if r.status_code != 200:
            motivos = {401: "clave no válida", 403: "la clave no tiene permiso para este modelo",
                       429: "demasiadas peticiones o sin créditos"}
            raise ErrorModelo(f"API de Roboflow: HTTP {r.status_code} ({motivos.get(r.status_code, 'error del servicio')}).")
        try:
            preds = r.json()["predictions"]
            dets = []
            for p in preds:
                x, y, w, h = (float(p[k]) for k in ("x", "y", "width", "height"))  # x, y = centro
                caja = tuple(int(round(v)) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
                dets.append(Deteccion(str(p["class"]), float(p["confidence"]), caja))
        except Exception:  # noqa: BLE001
            raise ErrorModelo("API de Roboflow: respuesta con formato inesperado.") from None
        return dets


def crear_blindaid(modo="auto", dispositivo="cuda:0", pesos=DIR / "pesos" / "blind_aid.pt", id_modelo=BLINDAID_ID,
                   fp16=True, api_cada_ms=1000, api_max=200, reusar_api=True):
    """Construye el detector. «auto» = archivo si existe; si no, roboflow si hay clave. Nunca elige «api»."""
    if modo not in MODOS_BLINDAID:
        raise ErrorModelo(f"modo de blind_aid desconocido '{modo}' (usa {', '.join(MODOS_BLINDAID)})")
    if modo == "auto":
        if Path(pesos).is_file():
            modo = "archivo"
        elif clave_roboflow():
            modo = "roboflow"
        else:
            raise ErrorModelo(
                "no hay forma de cargar blind_aid en modo «auto». Opciones:\n"
                f"  1) roboflow: define la variable de entorno {VARIABLE_CLAVE} e instala requirements-roboflow.txt\n"
                f"  2) archivo : pon tus pesos en {pesos} (o indica --pesos-blindaid)\n"
                f"  3) api     : --blindaid api (con {VARIABLE_CLAVE}; envía las imágenes a Roboflow y gasta créditos)\n"
                "  4) sin blind_aid: --blindaid no"
            )
    if modo == "no":
        return BlindAidNulo()
    if modo == "archivo":
        return BlindAidArchivo(pesos, dispositivo, fp16)
    if modo == "roboflow":
        return BlindAidRoboflow(id_modelo, dispositivo)
    return BlindAidApi(id_modelo, api_cada_ms, api_max, reusar_api)
