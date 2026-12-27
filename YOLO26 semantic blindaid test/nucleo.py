"""Procesamiento de un frame: segmentar, detectar y dibujar las capas. No importa torch."""
import time

import cv2
import numpy as np

import modelos
from modelos import ErrorModelo

IMGSZ_OPCIONES = (512, 640, 768, 1024)
IGNORAR = 255

CLASES_CITYSCAPES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
    "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
)
# Paleta oficial de Cityscapes (RGB), en el orden de las clases.
_PALETA_RGB = (
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153), (153, 153, 153),
    (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
)
PALETA_BGR = np.zeros((256, 3), np.uint8)
PALETA_BGR[:len(_PALETA_RGB)] = np.array(_PALETA_RGB, np.uint8)[:, ::-1]

# Grupos de blind_aid y color de sus cajas (BGR).
_DESNIVELES = {"curb", "downstair", "upstair", "stairs"}
_MRT = {"elevator", "escalator", "handrail", "gate", "train"}
COLORES_GRUPO = {"tactil": (0, 255, 255), "desnivel": (0, 0, 255), "mrt": (255, 200, 0), "resto": (0, 255, 0)}


def grupo_de(clase):
    if "tactile paving" in clase:
        return "tactil"
    if clase in _DESNIVELES:
        return "desnivel"
    if clase in _MRT:
        return "mrt"
    return "resto"


def color_hex(bgr):
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def nombre_semantico(nombres, i):
    try:
        return nombres[i]
    except (KeyError, IndexError):
        return str(i)


def colores_semantica(nombres):
    """{clase: «#rrggbb»} para las barras de la página."""
    return {nombre_semantico(nombres, i): color_hex(PALETA_BGR[i]) for i in range(len(CLASES_CITYSCAPES))}


def porcentajes(mask, nombres, minimo=0.5):
    """{clase: % de la imagen} de las clases con al menos «minimo» %, de mayor a menor."""
    cuentas = np.bincount(mask.ravel(), minlength=256)
    pares = [(nombre_semantico(nombres, i), 100.0 * int(n) / mask.size)
             for i, n in enumerate(cuentas) if i != IGNORAR and n]
    pares = sorted((p for p in pares if p[1] >= minimo), key=lambda p: -p[1])
    return {k: round(v, 1) for k, v in pares}


def pintar_mascara(img, mask, alfa):
    """Mezcla la paleta sobre img (en el sitio); los píxeles 255 quedan intactos."""
    mezcla = cv2.addWeighted(img, 1.0 - alfa, PALETA_BGR[mask], alfa, 0)
    valido = mask != IGNORAR
    img[valido] = mezcla[valido]


def recortar(detecciones, w, h):
    """Cajas dentro de la imagen; se quitan las que quedan vacías."""
    salida = []
    for d in detecciones:
        x1, y1, x2, y2 = d.caja
        x1, x2 = (min(max(int(v), 0), w - 1) for v in (x1, x2))
        y1, y2 = (min(max(int(v), 0), h - 1) for v in (y1, y2))
        if x2 > x1 and y2 > y1:
            salida.append(modelos.Deteccion(d.clase, d.conf, (x1, y1, x2, y2)))
    return salida


def dibujar_cajas(img, detecciones):
    w = img.shape[1]
    escala = max(0.4, min(img.shape[:2]) / 900)
    grosor = 2 if min(img.shape[:2]) >= 360 else 1
    for d in detecciones:
        color = COLORES_GRUPO[grupo_de(d.clase)]
        x1, y1, x2, y2 = d.caja
        cv2.rectangle(img, (x1, y1), (x2, y2), color, grosor)
        texto = f"{d.clase} {d.conf:.2f}".encode("ascii", "replace").decode("ascii")
        (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
        tx = max(0, min(x1, w - tw - 4))
        ty = y1 - th - base - 2
        if ty < 0:
            ty = y1
        cv2.rectangle(img, (tx, ty), (tx + tw + 4, ty + th + base + 2), color, -1)
        cv2.putText(img, texto, (tx + 2, ty + th + 1), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 1, cv2.LINE_AA)


def procesar_imagen(bgr, semantico, blindaid, cfg, cliente=None):
    """(imagen anotada, métricas). No modifica bgr.

    Si falla blind_aid, se conserva la semántica y el motivo va en métricas["aviso"].
    """
    h, w = bgr.shape[:2]
    t0 = time.perf_counter()
    mask = None
    if cfg["capa_sem"]:
        mask = semantico.segmentar(bgr, imgsz=cfg["imgsz"])
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    t1 = time.perf_counter()
    dets, avisos, edad = [], [], None
    if cfg["capa_blind"]:
        try:
            dets = blindaid.detectar(bgr, cfg["conf"], cliente=cliente)
            edad = blindaid.edad_ms
        except ErrorModelo as e:
            avisos.append(f"blind_aid: {modelos.limpiar_clave(e)}")
        except Exception as e:  # noqa: BLE001
            if modelos.es_sin_memoria(e):
                modelos.vaciar_cache_gpu()
                avisos.append("blind_aid: la GPU se quedó sin memoria")
            else:
                avisos.append(f"blind_aid falló: {type(e).__name__}: {modelos.limpiar_clave(e)[:200]}")
        if blindaid.agotada:
            avisos.append("blind_aid: se alcanzó el tope de imágenes de la API (--api-max); ya no se envían más")
    t2 = time.perf_counter()
    salida = bgr.copy()
    if mask is not None:
        pintar_mascara(salida, mask, cfg["alfa"])
    dets = recortar(dets, w, h)
    dibujar_cajas(salida, dets)
    t3 = time.perf_counter()
    metricas = {
        "w": w,
        "h": h,
        "sem": (t1 - t0) * 1000,
        "blind": (t2 - t1) * 1000,
        "inf": (t2 - t0) * 1000,
        "dibujo": (t3 - t2) * 1000,
        "semantica": porcentajes(mask, semantico.nombres) if mask is not None else {},
        "detecciones": [{"clase": d.clase, "conf": round(d.conf, 3), "caja": list(d.caja)} for d in dets],
        "blind_edad_ms": edad,
    }
    if avisos:
        metricas["aviso"] = "; ".join(avisos)
    return salida, metricas


def procesar_frame(jpeg, semantico, blindaid, cfg, cliente=None):
    """JPEG de entrada -> (JPEG anotado, métricas en ms y resultados)."""
    t0 = time.perf_counter()
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ErrorModelo("JPEG no válido")
    t1 = time.perf_counter()
    salida, metricas = procesar_imagen(bgr, semantico, blindaid, cfg, cliente)
    t2 = time.perf_counter()
    ok, buf = cv2.imencode(".jpg", salida, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["calidad_jpeg"])])
    if not ok:
        raise ErrorModelo("no se pudo codificar el JPEG de salida")
    metricas["decod"] = (t1 - t0) * 1000
    metricas["cod"] = (time.perf_counter() - t2) * 1000
    return buf.tobytes(), metricas
