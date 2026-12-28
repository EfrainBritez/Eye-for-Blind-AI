import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch

import nucleo


def _jpeg(h=60, w=80, semilla=0):
    rng = np.random.default_rng(semilla)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _cfg(modelo, **extra):
    cfg = {"model": modelo.model, "mean": modelo.mean, "std": modelo.std, "input_size": 56, "colormap": "inferno",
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
    orig.torch = torch
    mean, std = modelo.mean, modelo.std
    frame = cv2.imdecode(np.frombuffer(_jpeg(90, 120, 3), np.uint8), cv2.IMREAD_COLOR)
    a = nucleo.preprocesar(frame, 56, mean, std)
    b = orig.preprocesar(frame, 56, mean, std)
    assert a.shape == b.shape and torch.equal(a, b)


def _sin_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_cuda_sin_gpu_falla_con_mensaje(monkeypatch):
    _sin_gpu(monkeypatch)
    with pytest.raises(nucleo.ErrorModelo) as e:
        nucleo.elegir_dispositivo("cuda")
    msg = str(e.value)
    assert torch.__version__ in msg and "cu128" in msg and "is_available() es False" in msg
    with pytest.raises(nucleo.ErrorModelo):
        nucleo.elegir_dispositivo()  # cuda es el valor por defecto


def test_auto_cae_a_cpu_con_aviso(monkeypatch, capsys):
    _sin_gpu(monkeypatch)
    assert nucleo.elegir_dispositivo("auto").type == "cpu"
    assert "AVISO" in capsys.readouterr().err


def test_falla_si_la_operacion_real_falla(monkeypatch):
    def sin_kernel():
        raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nucleo, "_operacion_real", sin_kernel)
    with pytest.raises(nucleo.ErrorModelo, match="no kernel image"):
        nucleo.elegir_dispositivo("cuda")


@pytest.mark.parametrize("dispositivo,fp16,llama_half", [
    ("cuda", True, True), ("cuda", False, False), ("cpu", True, False)])
def test_half_solo_en_cuda(dispositivo, fp16, llama_half):
    model = MagicMock()
    for metodo in ("float", "to", "eval", "half"):
        getattr(model, metodo).return_value = model
    nucleo.preparar_modelo(model, torch.device(dispositivo), fp16)
    assert model.half.called is llama_half


def test_cpu_se_queda_en_fp32(modelo):
    assert modelo.fp16 is False and next(modelo.model.parameters()).dtype == torch.float32


def test_postproceso_equivale_al_original():
    """Mismo camino que depth_camara_vivo (interpolar, percentiles numpy) frente al de tensores."""
    rng = np.random.default_rng(1)
    ema_o, ema_t = nucleo.NormalizadorEMA(0.3), nucleo.NormalizadorEMA(0.3)
    for i in range(3):
        base = rng.random((4, 6)).astype(np.float32) * (5 + i)
        d = torch.nn.functional.interpolate(torch.from_numpy(base)[None, None], size=(56, 98),
                                            mode="bicubic", align_corners=False)[0]
        full = torch.nn.functional.interpolate(d.unsqueeze(1), size=(240, 420), mode="bilinear",
                                               align_corners=False)[0, 0].numpy()
        a = ema_o.aplicar(full).astype(int)
        b = ema_t.aplicar_tensor(d, (240, 420))
        assert b.dtype == torch.uint8 and tuple(b.shape) == (240, 420)
        dif = np.abs(a - b.numpy().astype(int))
        assert dif.mean() < 1.5 and dif.max() <= 6, (dif.mean(), dif.max())


def test_medir_latencia(modelo):
    import verificar_cuda
    media, p95 = verificar_cuda.medir(modelo, 56, repeticiones=3, calentamiento=1)
    assert 0 < media and 0 < p95


@pytest.mark.skipif(not nucleo.cuda_utilizable()[0], reason="sin GPU CUDA utilizable")
def test_procesar_frame_en_gpu_fp16():
    m = nucleo.cargar_modelo(pesos_aleatorios=True, dispositivo="cuda", fp16=True)
    assert m.fp16 and next(m.model.parameters()).dtype == torch.float16
    salida, t = nucleo.procesar_frame(_jpeg(60, 80), nucleo.NormalizadorEMA(), _cfg(m))
    assert cv2.imdecode(np.frombuffer(salida, np.uint8), cv2.IMREAD_COLOR).shape == (60, 80, 3)
    assert t["inf"] > 0
