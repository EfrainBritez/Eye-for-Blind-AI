import base64
import traceback

import numpy as np
import pytest
import requests

import modelos

CLAVE = "clave-falsa-123456"
IMG = np.zeros((100, 200, 3), np.uint8)


class Respuesta:
    def __init__(self, status=200, datos=None):
        self.status_code = status
        self.datos = datos if datos is not None else {"predictions": [
            {"x": 50, "y": 40, "width": 20, "height": 10, "confidence": 0.9, "class": "curb", "class_id": 13}]}

    def json(self):
        return self.datos


class Reloj:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def dormir(self, s):
        self.t += s


@pytest.fixture
def llamadas(monkeypatch):
    monkeypatch.setenv(modelos.VARIABLE_CLAVE, CLAVE)
    registro = []

    def post(url, **kw):
        registro.append((url, kw))
        return Respuesta()

    monkeypatch.setattr(requests, "post", post)
    return registro


@pytest.fixture
def clases_falsas(monkeypatch):
    for nombre in ("BlindAidArchivo", "BlindAidRoboflow", "BlindAidApi"):
        monkeypatch.setattr(modelos, nombre, type(nombre, (), {"__init__": lambda self, *a, **k: None}))


def test_auto_prefiere_el_archivo(tmp_path, monkeypatch, clases_falsas):
    monkeypatch.setenv(modelos.VARIABLE_CLAVE, CLAVE)
    pesos = tmp_path / "blind_aid.pt"
    pesos.write_bytes(b"x")
    assert type(modelos.crear_blindaid("auto", "cpu", pesos)).__name__ == "BlindAidArchivo"


def test_auto_usa_roboflow_con_clave_y_nunca_api(tmp_path, monkeypatch, clases_falsas):
    monkeypatch.setenv(modelos.VARIABLE_CLAVE, CLAVE)
    assert type(modelos.crear_blindaid("auto", "cpu", tmp_path / "no.pt")).__name__ == "BlindAidRoboflow"


def test_auto_sin_nada_explica_las_opciones(tmp_path, monkeypatch):
    monkeypatch.delenv(modelos.VARIABLE_CLAVE, raising=False)
    with pytest.raises(modelos.ErrorModelo) as e:
        modelos.crear_blindaid("auto", "cpu", tmp_path / "no.pt")
    for texto in ("roboflow", "archivo", "api", "--blindaid no"):
        assert texto in str(e.value)


def test_modo_no():
    b = modelos.crear_blindaid("no")
    assert b.nombre_modo == "no" and b.detectar(IMG, 0.4) == []


def test_api_centro_a_esquinas(llamadas):
    b = modelos.BlindAidApi()
    assert b.detectar(IMG, 0.4) == [modelos.Deteccion("curb", 0.9, (40, 35, 60, 45))]
    url, kw = llamadas[0]
    assert url == "https://serverless.roboflow.com/blind_aid_yolov8n-o7fs2/7"
    assert kw["params"] == {"confidence": 0.4} and kw["timeout"] == 10
    assert kw["headers"]["Authorization"] == f"Bearer {CLAVE}"
    assert base64.b64decode(kw["data"])[:2] == b"\xff\xd8"


def test_api_intervalo_y_cache_por_cliente(llamadas):
    reloj = Reloj()
    b = modelos.BlindAidApi(cada_ms=1000, reloj=reloj)
    primeras = b.detectar(IMG, 0.4, cliente=1)
    reloj.t += 0.3
    assert b.detectar(IMG, 0.4, cliente=1) == primeras
    assert b.edad_ms == pytest.approx(300)
    assert b.detectar(IMG, 0.4, cliente=2) == []  # otro cliente no recibe cajas ajenas
    assert b.detectar(np.zeros((200, 100, 3), np.uint8), 0.4, cliente=1) == []  # cambió la forma
    assert len(llamadas) == 1
    reloj.t += 1.0
    b.detectar(IMG, 0.4, cliente=1)
    assert len(llamadas) == 2 and b.edad_ms == 0


def test_api_sin_reuso_espera(llamadas):
    reloj = Reloj()
    b = modelos.BlindAidApi(cada_ms=1000, reusar=False, reloj=reloj, dormir=reloj.dormir)
    b.detectar(IMG, 0.4)
    b.detectar(IMG, 0.4)
    assert len(llamadas) == 2 and reloj.t == pytest.approx(101.0)


def test_api_tope(llamadas):
    reloj = Reloj()
    b = modelos.BlindAidApi(cada_ms=0, maximo=2, reloj=reloj)
    for _ in range(5):
        b.detectar(IMG, 0.4)
    assert len(llamadas) == 2 and b.agotada
    assert b.detectar(IMG, 0.4) == []


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_api_errores_http_sin_clave(monkeypatch, status):
    monkeypatch.setenv(modelos.VARIABLE_CLAVE, CLAVE)
    monkeypatch.setattr(requests, "post", lambda *a, **k: Respuesta(status, {"message": CLAVE}))
    with pytest.raises(modelos.ErrorModelo) as e:
        modelos.BlindAidApi().detectar(IMG, 0.4)
    assert str(status) in str(e.value) and CLAVE not in str(e.value)


def test_api_error_de_red_sin_clave(monkeypatch):
    monkeypatch.setenv(modelos.VARIABLE_CLAVE, CLAVE)

    def post(*a, **k):
        raise requests.ConnectionError(f"fallo con Bearer {CLAVE}")

    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(modelos.ErrorModelo) as e:
        modelos.BlindAidApi().detectar(IMG, 0.4)
    completo = "".join(traceback.format_exception(e.type, e.value, e.tb))
    assert CLAVE not in str(e.value) and f"Bearer {CLAVE}" not in completo


def test_api_sin_clave(monkeypatch):
    monkeypatch.delenv(modelos.VARIABLE_CLAVE, raising=False)
    with pytest.raises(modelos.ErrorModelo):
        modelos.BlindAidApi()
