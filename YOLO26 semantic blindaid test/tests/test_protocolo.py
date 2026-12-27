import pytest

import protocolo


def test_frame_ida_y_vuelta():
    datos = protocolo.empaquetar_frame(7, 1234.5, b"\xff\xd8jpeg")
    assert protocolo.desempaquetar_frame(datos) == (7, 1234.5, b"\xff\xd8jpeg")


def test_resultado_ida_y_vuelta():
    m = {"inf": 12.5, "w": 640, "h": 480, "semantica": {"sidewalk": 30.5}}
    datos = protocolo.empaquetar_resultado(3, 99.25, m, b"JPEGDATA")
    assert protocolo.desempaquetar_resultado(datos) == (3, 99.25, m, b"JPEGDATA")


def test_cabeceras_con_tamano_esperado():
    assert len(protocolo.empaquetar_frame(1, 0.0, b"")) == 16
    assert len(protocolo.empaquetar_resultado(1, 0.0, {}, b"")) == 20 + 2


def test_magic_invalido():
    datos = bytearray(protocolo.empaquetar_frame(1, 0.0, b"x"))
    datos[0:4] = b"XXXX"
    with pytest.raises(protocolo.ErrorProtocolo):
        protocolo.desempaquetar_frame(bytes(datos))
    datos = bytearray(protocolo.empaquetar_resultado(1, 0.0, {}, b"x"))
    datos[0:4] = b"DAF1"
    with pytest.raises(protocolo.ErrorProtocolo):
        protocolo.desempaquetar_resultado(bytes(datos))


def test_cabecera_corta():
    with pytest.raises(protocolo.ErrorProtocolo):
        protocolo.desempaquetar_frame(b"DAF1\x00")
    with pytest.raises(protocolo.ErrorProtocolo):
        protocolo.desempaquetar_resultado(b"DAR1" + b"\x00" * 8)


def test_json_truncado():
    datos = protocolo.empaquetar_resultado(1, 0.0, {"a": 1}, b"")
    with pytest.raises(protocolo.ErrorProtocolo):
        protocolo.desempaquetar_resultado(datos[:-3])
