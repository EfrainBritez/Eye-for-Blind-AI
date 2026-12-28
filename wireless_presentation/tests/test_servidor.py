import asyncio
import json
import ssl

import aiohttp
import cv2
import numpy as np
import pytest
from aiohttp import web

import certificado
import nucleo
import protocolo
import servidor


def _jpeg(semilla=0):
    rng = np.random.default_rng(semilla)
    return cv2.imencode(".jpg", rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))[1].tobytes()


class Entorno:
    """Servidor en proceso con TLS en puerto efímero."""

    def __init__(self, modelo, tmp_path, max_clientes=4):
        cfg = {"colormap": "inferno", "ema": 0.1, "calidad_jpeg": 80, "input_size": 56}
        self.srv = servidor.Servidor(cfg, modelo, True, max_clientes)
        self.tmp = tmp_path

    async def __aenter__(self):
        crt, key = certificado.asegurar_certificado(self.tmp, ["127.0.0.1"])
        self.runner = web.AppRunner(servidor.crear_app(self.srv, crt))
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0, ssl_context=servidor.crear_contexto_ssl(crt, key))
        await site.start()
        self.puerto = self.runner.addresses[0][1]
        self.ctx = ssl.create_default_context(cafile=str(crt))  # verifica el certificado
        self.sesion = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc):
        await self.sesion.close()
        await self.runner.cleanup()

    def ws(self):
        return self.sesion.ws_connect(f"wss://127.0.0.1:{self.puerto}/ws", ssl=self.ctx)


async def _hola(ws):
    m = await ws.receive_json()
    assert m["tipo"] == "hola" and m["pesos_aleatorios"] is True
    assert m["dispositivo"] == "cpu fp32"
    return m


def ejecutar(coro):
    return asyncio.run(coro)


def test_veinte_frames_ids_correctos(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with e.ws() as ws:
                await _hola(ws)
                for i in range(1, 21):
                    await ws.send_bytes(protocolo.empaquetar_frame(i, float(i), _jpeg(i)))
                    msg = await ws.receive(timeout=30)
                    id_, t, m, jpeg = protocolo.desempaquetar_resultado(msg.data)
                    assert id_ == i and t == float(i)
                    assert (m["w"], m["h"]) == (64, 48)
                    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    assert img.shape == (48, 64, 3)
                    assert m["servidor_total"] >= m["inf"] > 0
    ejecutar(prueba())


def test_cambio_de_colormap_en_caliente(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with e.ws() as ws:
                await _hola(ws)
                await ws.send_bytes(protocolo.empaquetar_frame(1, 0.0, _jpeg(1)))
                a = protocolo.desempaquetar_resultado((await ws.receive(timeout=30)).data)[3]
                await ws.send_json({"tipo": "config", "colormap": "jet", "ema": 0.5})
                m = await ws.receive_json(timeout=10)
                assert m["tipo"] == "config_ok" and m["config"]["colormap"] == "jet" and m["config"]["ema"] == 0.5
                await ws.send_bytes(protocolo.empaquetar_frame(2, 0.0, _jpeg(1)))
                b = protocolo.desempaquetar_resultado((await ws.receive(timeout=30)).data)[3]
                assert a != b
                # Valor inválido -> error, sin cambiar la configuración
                await ws.send_json({"tipo": "config", "input_size": 55})
                m = await ws.receive_json(timeout=10)
                assert m["tipo"] == "error"
                assert e.srv.cfg["input_size"] == 56
    ejecutar(prueba())


def test_dos_clientes_una_sola_inferencia(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with e.ws() as w1, e.ws() as w2:
                await _hola(w1)
                await _hola(w2)

                async def cliente(ws, base):
                    vistos = []
                    for i in range(base, base + 6):
                        await ws.send_bytes(protocolo.empaquetar_frame(i, 0.0, _jpeg(i)))
                        r = protocolo.desempaquetar_resultado((await ws.receive(timeout=60)).data)
                        vistos.append(r[0])
                    return vistos

                r1, r2 = await asyncio.gather(cliente(w1, 100), cliente(w2, 200))
                assert r1 == list(range(100, 106)) and r2 == list(range(200, 206))
                assert e.srv.max_concurrente == 1
    ejecutar(prueba())


def test_dos_frames_sin_esperar_descarta(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with e.ws() as ws:
                await _hola(ws)
                # 1 entra a inferir; mientras tanto 2 queda pendiente y 3 lo reemplaza
                await ws.send_bytes(protocolo.empaquetar_frame(1, 0.0, _jpeg(1)))
                for _ in range(500):
                    if e.srv._en_inferencia == 1:
                        break
                    await asyncio.sleep(0.01)
                assert e.srv._en_inferencia == 1
                for i in (2, 3):
                    await ws.send_bytes(protocolo.empaquetar_frame(i, 0.0, _jpeg(i)))
                texto, binarios = [], []
                while len(binarios) < 2:
                    msg = await ws.receive(timeout=60)
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        texto.append(json.loads(msg.data))
                    else:
                        binarios.append(protocolo.desempaquetar_resultado(msg.data)[0])
                assert {"tipo": "descartado", "id": 2} in texto
                assert binarios == [1, 3]
                assert e.srv.total_descartados == 1
    ejecutar(prueba())


def test_ocupado_si_supera_max_clientes(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path, max_clientes=1) as e:
            async with e.ws() as w1:
                await _hola(w1)
                async with e.ws() as w2:
                    m = await w2.receive_json(timeout=10)
                    assert m["tipo"] == "ocupado"
    ejecutar(prueba())


def test_rutas_http(modelo, tmp_path):
    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            base = f"https://127.0.0.1:{e.puerto}"
            for ruta, tipo in (("/", "text/html"), ("/static/app.js", "javascript"), ("/static/estilo.css", "css"),
                               ("/certificado.crt", "x509"), ("/salud", "json")):
                async with e.sesion.get(base + ruta, ssl=e.ctx) as r:
                    assert r.status == 200, ruta
                    assert tipo in r.headers["Content-Type"], ruta
            async with e.sesion.get(base + "/salud", ssl=e.ctx) as r:
                j = await r.json()
                assert j["pesos_aleatorios"] is True and j["modelo_cargado"] is True
                assert j["dispositivo"] == "cpu fp32" and "vram_mb" not in j
    ejecutar(prueba())


def test_oom_vacia_cache_y_da_error(modelo, tmp_path, monkeypatch):
    llamadas = []

    def sin_memoria(*_a):
        raise nucleo.torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(nucleo, "procesar_frame", sin_memoria)
    monkeypatch.setattr(nucleo.torch.cuda, "empty_cache", lambda: llamadas.append(1))

    async def prueba():
        async with Entorno(modelo, tmp_path) as e:
            async with e.ws() as ws:
                await _hola(ws)
                await ws.send_bytes(protocolo.empaquetar_frame(1, 0.0, _jpeg(1)))
                m = await ws.receive_json(timeout=10)
                assert m["tipo"] == "error" and m["id"] == 1 and "memoria" in m["msg"]
                assert llamadas == [1]
    ejecutar(prueba())
