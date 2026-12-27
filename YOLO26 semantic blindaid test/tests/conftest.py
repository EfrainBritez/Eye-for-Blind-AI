"""Modelos falsos: las pruebas no usan torch, internet ni clave."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import modelos  # noqa: E402
import nucleo  # noqa: E402


class SemanticoFalso:
    """Mitad superior «road» (0), mitad inferior «sidewalk» (1), cuadrante superior derecho ignorado (255)."""

    def __init__(self):
        self.nombres = dict(enumerate(nucleo.CLASES_CITYSCAPES))
        self.llamadas = 0

    def segmentar(self, bgr, imgsz=None):
        self.llamadas += 1
        h, w = bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        mask[h // 2:] = 1
        mask[:h // 2, w // 2:] = 255
        return mask


class BlindFalso(modelos.BlindAid):
    nombre_modo = "archivo"
    clases = ["curb", "person"]

    def __init__(self, detecciones=None, fallo=None):
        self.detecciones = detecciones if detecciones is not None else [
            modelos.Deteccion("curb", 0.87, (-10, 5, 30, 500))]
        self.fallo = fallo
        self.llamadas = 0

    def detectar(self, bgr, conf, cliente=None):
        self.llamadas += 1
        if self.fallo:
            raise self.fallo
        return [d for d in self.detecciones if d.conf >= conf]


@pytest.fixture
def semantico():
    return SemanticoFalso()


@pytest.fixture
def blindaid():
    return BlindFalso()


@pytest.fixture
def cfg():
    return {"capa_sem": True, "capa_blind": True, "alfa": 0.5, "conf": 0.4, "imgsz": 640, "calidad_jpeg": 80}
