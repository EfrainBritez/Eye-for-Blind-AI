import cv2
import numpy as np
import pytest

import modelos
import nucleo
from conftest import BlindFalso


def _gris(h=80, w=120):
    return np.full((h, w, 3), 100, np.uint8)


def _jpeg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_paleta_oficial_en_bgr():
    assert tuple(nucleo.PALETA_BGR[0]) == (128, 64, 128)  # road
    assert tuple(nucleo.PALETA_BGR[1]) == (232, 35, 244)  # sidewalk
    assert tuple(nucleo.PALETA_BGR[255]) == (0, 0, 0)


def test_255_no_se_pinta_y_no_modifica_la_entrada(semantico, blindaid, cfg):
    cfg["capa_blind"] = False
    img = _gris()
    salida, _ = nucleo.procesar_imagen(img, semantico, blindaid, cfg)
    assert (salida[:40, 60:] == 100).all()
    assert (salida[50, 10] != 100).any()
    assert (img == 100).all()


def test_porcentajes(semantico, blindaid, cfg):
    _, m = nucleo.procesar_imagen(_gris(), semantico, blindaid, cfg)
    assert m["semantica"] == {"sidewalk": 50.0, "road": 25.0}
    assert list(m["semantica"]) == ["sidewalk", "road"]


def test_porcentajes_omite_clases_minimas():
    mask = np.zeros((100, 100), np.uint8)
    mask[0, :10] = 11  # 0.1 %
    assert nucleo.porcentajes(mask, nucleo.CLASES_CITYSCAPES) == {"road": 99.9}


def test_cajas_recortadas(semantico, blindaid, cfg):
    _, m = nucleo.procesar_imagen(_gris(), semantico, blindaid, cfg)
    assert m["detecciones"] == [{"clase": "curb", "conf": 0.87, "caja": [0, 5, 30, 79]}]


def test_caja_fuera_de_la_imagen_se_descarta():
    fuera = modelos.Deteccion("car", 0.9, (500, 500, 600, 600))
    assert nucleo.recortar([fuera], 120, 80) == []


@pytest.mark.parametrize("clase,grupo", [
    ("stop tactile paving", "tactil"), ("curb", "desnivel"), ("escalator", "mrt"), ("person", "resto")])
def test_grupos(clase, grupo):
    assert nucleo.grupo_de(clase) == grupo


def test_capa_blind_apagada_no_llama(semantico, blindaid, cfg):
    cfg["capa_blind"] = False
    _, m = nucleo.procesar_imagen(_gris(), semantico, blindaid, cfg)
    assert blindaid.llamadas == 0 and m["detecciones"] == []


def test_capa_semantica_apagada_no_llama(semantico, blindaid, cfg):
    cfg["capa_sem"] = False
    _, m = nucleo.procesar_imagen(_gris(), semantico, blindaid, cfg)
    assert semantico.llamadas == 0 and m["semantica"] == {}


def test_fallo_de_blindaid_no_tira_la_semantica(semantico, cfg):
    roto = BlindFalso(fallo=RuntimeError("se rompió"))
    _, m = nucleo.procesar_imagen(_gris(), semantico, roto, cfg)
    assert m["semantica"] and m["detecciones"] == []
    assert "se rompió" in m["aviso"]


def test_procesar_frame(semantico, blindaid, cfg):
    salida, m = nucleo.procesar_frame(_jpeg(_gris()), semantico, blindaid, cfg, cliente=1)
    assert cv2.imdecode(np.frombuffer(salida, np.uint8), cv2.IMREAD_COLOR).shape == (80, 120, 3)
    assert (m["w"], m["h"]) == (120, 80)
    for clave in ("decod", "sem", "blind", "dibujo", "cod", "inf"):
        assert m[clave] >= 0
    assert m["blind_edad_ms"] is None and "aviso" not in m


def test_jpeg_invalido(semantico, blindaid, cfg):
    with pytest.raises(modelos.ErrorModelo):
        nucleo.procesar_frame(b"no es un jpeg", semantico, blindaid, cfg)
