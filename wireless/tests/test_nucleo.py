import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

import nucleo


def _jpeg(h=60, w=80, semilla=0):
    rng = np.random.default_rng(semilla)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _cfg(modelo, **extra):
    model, mean, std = modelo
    cfg = {"model": model, "mean": mean, "std": std, "input_size": 56, "colormap": "inferno",
           "ema": 0.1, "calidad_jpeg": 80}
    cfg.update(extra)
    return cfg


def test_procesar_frame_forma_y_dtype(modelo):
    salida, t = nucleo.procesar_frame(_jpeg(60, 80), nucleo.NormalizadorEMA(), _cfg(modelo))
    img = cv2.imdecode(np.frombuffer(salida, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (60, 80, 3) and img.dtype == np.uint8
    assert (t["w"], t["h"]) == (80, 60)
    for k in ("decod", "pre", "inf", "post", "cod"):
        assert t[k] >= 0


def test_ema_dtype_y_reinicio_por_forma():
    ema = nucleo.NormalizadorEMA(0.5)
    r = ema.aplicar(np.random.rand(10, 12).astype(np.float32))
    assert r.dtype == np.uint8 and r.shape == (10, 12)
    ema.aplicar(np.random.rand(10, 12).astype(np.float32) * 100)
    lo_antes = ema.lo
    ema.aplicar(np.random.rand(6, 6).astype(np.float32) * 1000)  # otra forma: reinicia
    assert ema.lo != lo_antes and ema.forma == (6, 6)


def test_jpeg_invalido(modelo):
    with pytest.raises(nucleo.ErrorModelo):
        nucleo.procesar_frame(b"no es jpeg", nucleo.NormalizadorEMA(), _cfg(modelo))


def test_equivalencia_con_original(modelo):
    ruta = Path(__file__).resolve().parent.parent.parent / "depth_camara_vivo.py"
    if not ruta.is_file():
        pytest.skip("no existe depth_camara_vivo.py en la carpeta padre")
    spec = importlib.util.spec_from_file_location("depth_camara_vivo", ruta)
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    orig.cv2, orig.np = cv2, np
    import torch
    orig.torch = torch
    _, mean, std = modelo
    frame = cv2.imdecode(np.frombuffer(_jpeg(90, 120, 3), np.uint8), cv2.IMREAD_COLOR)
    a = nucleo.preprocesar(frame, 56, mean, std)
    b = orig.preprocesar(frame, 56, mean, std)
    assert a.shape == b.shape and torch.equal(a, b)
