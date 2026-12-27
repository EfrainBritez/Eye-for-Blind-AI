"""Con los modelos de verdad. Omitido por defecto; en PowerShell:

    $env:PROBAR_MODELOS="1"; python -m pytest -q tests/test_modelos_reales.py

Descarga pesos la primera vez. Nunca usa la API de Roboflow.
"""
import os

import numpy as np
import pytest

import modelos
import nucleo

pytestmark = pytest.mark.skipif(os.environ.get("PROBAR_MODELOS") != "1", reason="define PROBAR_MODELOS=1")

IMG = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def dispositivo():
    return modelos.elegir_dispositivo("auto")


def test_semantico(dispositivo):
    s = modelos.Semantico(modelos.DIR / "pesos" / "yolo26n-sem.pt", dispositivo, imgsz=640)
    assert [s.nombres[i] for i in range(len(s.nombres))] == list(nucleo.CLASES_CITYSCAPES)
    mask = s.segmentar(IMG)
    assert mask.shape == IMG.shape[:2] and mask.dtype == np.uint8


def test_blindaid(dispositivo):
    b = modelos.crear_blindaid("auto", dispositivo)
    assert set(b.clases) == set(modelos.CLASES_BLINDAID)
    assert isinstance(b.detectar(IMG, 0.4), list)
