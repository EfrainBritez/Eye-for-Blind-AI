"""Argumentos y carga de modelos comunes a servidor.py, probar_archivo.py y verificar_entorno.py."""
import numpy as np

import modelos
import nucleo


def agregar_args_modelo(p):
    g = p.add_argument_group("modelos")
    g.add_argument("--dispositivo", choices=modelos.DISPOSITIVOS, default="cuda",
                   help="cuda (def., falla si no hay GPU utilizable), cpu o auto (GPU y si no, CPU con aviso)")
    g.add_argument("--sin-fp16", action="store_true", help="en CUDA, usar fp32 en lugar de fp16")
    g.add_argument("--pesos-semantico", default=str(modelos.DIR / "pesos" / "yolo26n-sem.pt"),
                   help="pesos semánticos (def. pesos/yolo26n-sem.pt; se descargan si faltan)")
    g.add_argument("--blindaid", choices=modelos.MODOS_BLINDAID, default="auto",
                   help="cómo cargar blind_aid (def. auto; auto nunca elige api)")
    g.add_argument("--pesos-blindaid", default=str(modelos.DIR / "pesos" / "blind_aid.pt"),
                   help="pesos propios para el modo archivo (def. pesos/blind_aid.pt)")
    g.add_argument("--blindaid-id", default=modelos.BLINDAID_ID, help="id del modelo en Roboflow")
    g.add_argument("--api-cada-ms", type=int, default=1000, help="modo api: intervalo mínimo entre llamadas (def. 1000)")
    g.add_argument("--api-max", type=int, default=200, help="modo api: máximo de imágenes enviadas por ejecución (def. 200)")
    g.add_argument("--conf", type=float, default=0.4, help="confianza mínima de blind_aid, 0.05 a 0.95 (def. 0.4)")
    g.add_argument("--alfa", type=float, default=0.45, help="opacidad de la capa semántica, 0 a 1 (def. 0.45)")
    g.add_argument("--imgsz", type=int, choices=nucleo.IMGSZ_OPCIONES, default=1024,
                   help="tamaño de entrada del modelo semántico (def. 1024)")


def validar_args_modelo(a):
    """Mensaje de error o None."""
    if not 0.05 <= a.conf <= 0.95:
        return "--conf debe estar entre 0.05 y 0.95."
    if not 0 <= a.alfa <= 1:
        return "--alfa debe estar entre 0 y 1."
    if a.api_cada_ms < 0:
        return "--api-cada-ms no puede ser negativo."
    if a.api_max < 0:
        return "--api-max no puede ser negativo."
    return None


def cargar_modelos(a, reusar_api=True):
    """(dispositivo, semantico, blindaid). Lanza modelos.ErrorModelo."""
    dispositivo = modelos.elegir_dispositivo(a.dispositivo)  # falla antes de descargar nada
    fp16 = not a.sin_fp16
    # blind_aid primero: si faltan opciones se avisa antes de cargar el semántico.
    blindaid = modelos.crear_blindaid(a.blindaid, dispositivo, a.pesos_blindaid, a.blindaid_id, fp16,
                                      a.api_cada_ms, a.api_max, reusar_api)
    semantico = modelos.Semantico(a.pesos_semantico, dispositivo, fp16, a.imgsz)
    return dispositivo, semantico, blindaid


def calentar(semantico, blindaid, imgsz, veces=2):
    """Primera inferencia (lenta) con imágenes negras. NUNCA llama a la API."""
    for h, w in ((720, 960), (960, 540)):  # horizontal y vertical
        img = np.zeros((h, w, 3), np.uint8)
        for _ in range(veces):
            semantico.segmentar(img, imgsz=imgsz)
            if blindaid.nombre_modo in ("roboflow", "archivo"):
                blindaid.detectar(img, 0.4)
