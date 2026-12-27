"""Protocolo binario cliente <-> servidor (little-endian).

Cliente -> servidor: "<4sId"  = b"DAF1", id (uint32), t_cliente (float64) + JPEG.
Servidor -> cliente: "<4sIdI" = b"DAR1", id, t_cliente, len_json (uint32) + JSON + JPEG.
"""
import json
import struct

MAGIC_FRAME = b"DAF1"
MAGIC_RESULTADO = b"DAR1"
_FMT_FRAME = struct.Struct("<4sId")
_FMT_RESULTADO = struct.Struct("<4sIdI")


class ErrorProtocolo(ValueError):
    pass


def empaquetar_frame(id_, t_cliente, jpeg):
    return _FMT_FRAME.pack(MAGIC_FRAME, id_, t_cliente) + bytes(jpeg)


def desempaquetar_frame(datos):
    if len(datos) < _FMT_FRAME.size:
        raise ErrorProtocolo("cabecera de frame demasiado corta")
    magic, id_, t_cliente = _FMT_FRAME.unpack_from(datos)
    if magic != MAGIC_FRAME:
        raise ErrorProtocolo(f"magic de frame inválido: {magic!r}")
    return id_, t_cliente, bytes(datos[_FMT_FRAME.size:])


def empaquetar_resultado(id_, t_cliente, metricas, jpeg):
    js = json.dumps(metricas, separators=(",", ":")).encode("utf-8")
    return _FMT_RESULTADO.pack(MAGIC_RESULTADO, id_, t_cliente, len(js)) + js + bytes(jpeg)


def desempaquetar_resultado(datos):
    if len(datos) < _FMT_RESULTADO.size:
        raise ErrorProtocolo("cabecera de resultado demasiado corta")
    magic, id_, t_cliente, n = _FMT_RESULTADO.unpack_from(datos)
    if magic != MAGIC_RESULTADO:
        raise ErrorProtocolo(f"magic de resultado inválido: {magic!r}")
    ini = _FMT_RESULTADO.size
    if len(datos) < ini + n:
        raise ErrorProtocolo("JSON de métricas truncado")
    metricas = json.loads(bytes(datos[ini:ini + n]).decode("utf-8"))
    return id_, t_cliente, metricas, bytes(datos[ini + n:])
