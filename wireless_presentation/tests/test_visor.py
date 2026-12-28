"""Visor del monitor: protocolo, reparto de frames, fuente y control de acceso."""
import asyncio
from types import SimpleNamespace

import aiohttp
import pytest

import protocolo
import servidor
from test_servidor import Entorno, _hola, _jpeg, ejecutar


def _ws_visor(e, **kw):
    return e.sesion.ws_connect(f"wss://127.0.0.1:{e.puerto}/ws_visor", ssl=e.ctx, **kw)


async def _hola_visor(v):
    m = await v.receive_json(timeout=10)
    assert m["tipo"] == "hola" and m["pesos_aleatorios"] is True and m["dispositivo"] == "cpu fp32"
    return m


async def _frame_visor(v):
    """Siguiente frame del visor, saltando los avisos de estado."""
    while True:
        msg = await v.receive(timeout=30)
        if msg.type == aiohttp.WSMsgType.BINARY:
            return protocolo.desempaquetar_visor(msg.data)


async def _enviar(ws, id_):
    jpeg = _jpeg(id_)
    await ws.send_bytes(protocolo.empaquetar_frame(id_, 0.0, jpeg))
    r = protocolo.desempaquetar_resultado((await ws.receive(timeout=30)).data)
    assert r[0] == id_
    return jpeg, r[3]


async def _esperar(condicion):
    for _ in range(500):
        if condicion():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("la condición no se cumplió")


def test_protocolo_visor_ida_y_vuelta():
    meta = {"inf": 3.5, "config": {"colormap": "jet"}}
    datos = protocolo.empaquetar_visor(9, meta, b"ORIGINAL", b"PROF")
    assert protocolo.desempaquetar_visor(datos) == (9, meta, b"ORIGINAL", b"PROF")


def test_protocolo_visor_truncado_o_invalido():
    datos = protocolo.empaquetar_visor(1, {"a": 1}, b"ORIG", b"P")
    for n in (0, 8, 15, 18, len(datos) - 2, len(datos) - 1):
        with pytest.raises(protocolo.ErrorProtocolo):
            protocolo.desempaquetar_visor(datos[:n])
    with pytest.raises(protocolo.ErrorProtocolo):
        protocolo.desempaquetar_visor(b"XXXX" + datos[4:])


def test_visor_recibe_original_y_mapa(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            e.srv.urls = ["https://192.0.2.1:8443"]
            async with _ws_visor(e) as v:
                m = await _hola_visor(v)
                assert m["clientes"] == 0 and m["urls"] == e.srv.urls
                async with e.ws() as ws:
                    await _hola(ws)
                    assert await v.receive_json(timeout=10) == {"tipo": "estado", "clientes": 1}
                    await v.send_str("se ignora")
                    jpeg, mapa = await _enviar(ws, 5)
                    id_, meta, original, profundidad = await _frame_visor(v)
                    assert (id_, original, profundidad) == (5, jpeg, mapa)
                    assert meta["config"] == {"input_size": 56, "colormap": "inferno"}
                    assert meta["cliente"] == 1 and meta["servidor_total"] >= meta["inf"] > 0
                assert await v.receive_json(timeout=10) == {"tipo": "estado", "clientes": 0}
    ejecutar(prueba())


def test_visor_colgado_no_bloquea_al_celular(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with _ws_visor(e) as v:
                await _hola_visor(v)

                async def nunca(_datos):
                    await asyncio.Event().wait()

                e.srv.visores[0].ws.send_bytes = nunca
                async with e.ws() as ws:
                    await _hola(ws)
                    for i in range(1, 7):
                        _, mapa = await _enviar(ws, i)
                    # En la ranura queda solo el último frame.
                    id_, _, _, profundidad = protocolo.desempaquetar_visor(e.srv.visores[0].pendiente)
                    assert (id_, profundidad) == (6, mapa)
            await _esperar(lambda: not e.srv.visores)
    ejecutar(prueba())


def test_cerrar_con_visor_y_celular_conectados(modelo, tmp_path):
    async def prueba():
        e = Entorno(modelo, tmp_path)
        await e.__aenter__()
        v = await _ws_visor(e)
        await _hola_visor(v)
        ws = await e.ws()
        await _hola(ws)
        await asyncio.wait_for(e.runner.cleanup(), 10)
        assert e.srv.tarea.done() and not e.srv.visores
        await e.sesion.close()
    ejecutar(prueba())


def test_visores_no_ocupan_cupo_y_tienen_limite(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path, max_clientes=1) as e:
            visores = []
            for _ in range(servidor.MAX_VISORES):
                visores.append(await _ws_visor(e))
                await _hola_visor(visores[-1])
            async with _ws_visor(e) as extra:
                assert (await extra.receive_json(timeout=10))["tipo"] == "ocupado"
            async with e.ws() as ws:
                await _hola(ws)
                async with e.sesion.get(f"https://127.0.0.1:{e.puerto}/salud", ssl=e.ctx) as r:
                    j = await r.json()
                    assert j["clientes"] == 1 and j["visores"] == servidor.MAX_VISORES
            for v in visores:
                await v.close()
    ejecutar(prueba())


def test_fuente_estable_con_dos_celulares(modelo, tmp_path, monkeypatch):
    monkeypatch.setattr(servidor, "INACTIVIDAD_FUENTE", 60)

    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with _ws_visor(e) as v, e.ws() as w2:
                await _hola_visor(v)
                await _hola(w2)
                async with e.ws() as w1:
                    await _hola(w1)
                    await _enviar(w1, 100)
                    assert (await _frame_visor(v))[0] == 100
                    await _enviar(w2, 200)  # no es la fuente: no se publica
                    await _enviar(w1, 101)
                    assert (await _frame_visor(v))[0] == 101
                await _esperar(lambda: len(e.srv.conexiones) == 1)  # se desconectó la fuente
                await _enviar(w2, 201)
                assert (await _frame_visor(v))[0] == 201
                async with e.ws() as w3:
                    await _hola(w3)
                    await _enviar(w3, 300)
                    monkeypatch.setattr(servidor, "INACTIVIDAD_FUENTE", 0.1)
                    await asyncio.sleep(0.3)  # la fuente queda inactiva
                    await _enviar(w3, 301)
                    assert (await _frame_visor(v))[0] == 301
    ejecutar(prueba())


def test_acceso_no_local(modelo, tmp_path, monkeypatch):
    monkeypatch.setattr(servidor, "es_local", lambda request: False)

    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            url = f"https://127.0.0.1:{e.puerto}/visor"
            async with e.sesion.get(url, ssl=e.ctx) as r:
                assert r.status == 403 and "--visor-en-red" in await r.text()
            with pytest.raises(aiohttp.WSServerHandshakeError) as err:
                await _ws_visor(e)
            assert err.value.status == 403
            e.srv.visor_en_red = True
            async with e.sesion.get(url, ssl=e.ctx) as r:
                assert r.status == 200 and r.headers["Cache-Control"] == "no-cache"
            async with _ws_visor(e) as v:
                await _hola_visor(v)
    ejecutar(prueba())


@pytest.mark.parametrize("remota,local,esperado", [
    ("127.0.0.1", "127.0.0.1", True), ("::1", "::1", True), ("::ffff:127.0.0.1", "::", True),
    ("192.168.1.5", "192.168.1.5", True), ("::ffff:192.168.1.5", "192.168.1.5", True),
    ("192.168.1.9", "192.168.1.5", False), ("::ffff:192.168.1.9", "192.168.1.5", False),
    (None, "192.168.1.5", False)])
def test_es_local(remota, local, esperado):
    transporte = SimpleNamespace(get_extra_info=lambda _n: (local, 8443))
    assert servidor.es_local(SimpleNamespace(remote=remota, transport=transporte)) is esperado


def test_origin_ajeno_siempre_403(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            for en_red in (False, True):
                e.srv.visor_en_red = en_red
                for origen in ("https://malo.example", f"https://127.0.0.1:{e.puerto + 1}", "null"):
                    with pytest.raises(aiohttp.WSServerHandshakeError) as err:
                        await _ws_visor(e, origin=origen)
                    assert err.value.status == 403, origen
            async with _ws_visor(e, origin=f"https://127.0.0.1:{e.puerto}") as v:
                await _hola_visor(v)
    ejecutar(prueba())


def test_urls_del_celular_ordenadas():
    urls = servidor.urls_celular(["172.20.0.1", "10.0.0.2", "192.168.1.5"], 8443, None)
    assert urls == ["https://10.0.0.2:8443", "https://192.168.1.5:8443", "https://172.20.0.1:8443"]
    assert servidor.urls_celular(["10.0.0.2", "192.168.1.5"], 1, "192.168.1.5")[0] == "https://192.168.1.5:1"
