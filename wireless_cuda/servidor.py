#!/usr/bin/env python3
"""Versión CUDA (GPU NVIDIA). Servidor HTTPS + WebSocket: recibe frames JPEG del celular y devuelve el mapa de profundidad.

Una sola inferencia a la vez en todo el servidor; cada conexión tiene una ranura
«pendiente» (el frame nuevo reemplaza al pendiente y se avisa con «descartado»).
"""
import argparse
import asyncio
import json
import os
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import WSMsgType, web

import certificado
import nucleo
import protocolo

DIR = Path(__file__).resolve().parent
DIR_ESTATICOS = DIR / "static"
CAMPOS_CONFIG = ("colormap", "ema", "calidad_jpeg", "input_size")


class Conexion:
    """Estado por conexión WebSocket."""

    def __init__(self, ws, ident):
        self.ws = ws
        self.ident = ident
        self.pendiente = None  # (id, t_cliente, jpeg, t_llegada)
        self.ema = nucleo.NormalizadorEMA()
        self.descartados = 0
        self.procesados = 0
        self.errores = 0
        self.activa = True


class Servidor:
    def __init__(self, cfg, modelo, pesos_aleatorios, max_clientes=4):
        self.cfg = dict(cfg)  # colormap, ema, calidad_jpeg, input_size
        self.model, self.mean, self.std = modelo.model, modelo.mean, modelo.std
        self.dispositivo = modelo.dispositivo
        self.descripcion = modelo.descripcion()
        self.pesos_aleatorios = pesos_aleatorios
        self.max_clientes = max_clientes
        self.conexiones = []
        self._sig_ident = 0
        self._turno = 0  # índice para round-robin
        self.hay_trabajo = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inferencia")
        self._en_inferencia = 0
        self.max_concurrente = 0  # para verificar que nunca hay 2 inferencias a la vez
        self.total_procesados = 0
        self.total_descartados = 0
        self.suma_inf = 0.0
        self.suma_total = 0.0
        self.t_inicio = time.time()
        self.ruta_crt = None
        self.tarea = None

    # ---------- configuración ----------
    def cfg_inferencia(self):
        return {"model": self.model, "mean": self.mean, "std": self.std, **self.cfg}

    def validar_config(self, msg):
        """Devuelve (cambios, error)."""
        cambios = {}
        if "colormap" in msg:
            if msg["colormap"] not in nucleo.COLORMAPS:
                return None, f"colormap debe ser uno de {', '.join(nucleo.COLORMAPS)}"
            cambios["colormap"] = msg["colormap"]
        if "ema" in msg:
            try:
                v = float(msg["ema"])
            except (TypeError, ValueError):
                return None, "ema debe ser un número"
            if not 0 < v <= 1:
                return None, "ema debe estar en el rango (0, 1]"
            cambios["ema"] = v
        if "calidad_jpeg" in msg:
            try:
                v = int(msg["calidad_jpeg"])
            except (TypeError, ValueError):
                return None, "calidad_jpeg debe ser un entero"
            if not 10 <= v <= 100:
                return None, "calidad_jpeg debe estar entre 10 y 100"
            cambios["calidad_jpeg"] = v
        if "input_size" in msg:
            try:
                v = int(msg["input_size"])
            except (TypeError, ValueError):
                return None, "input_size debe ser un entero"
            if v < 14 or v > 1022 or v % 14 != 0:
                return None, "input_size debe ser múltiplo de 14 (14 a 1022)"
            cambios["input_size"] = v
        return cambios, None

    # ---------- inferencia ----------
    def _trabajo(self, jpeg, ema, cfg):
        """Se ejecuta en el hilo único del executor."""
        self._en_inferencia += 1
        self.max_concurrente = max(self.max_concurrente, self._en_inferencia)
        try:
            try:
                return nucleo.procesar_frame(jpeg, ema, cfg)
            except nucleo.torch.cuda.OutOfMemoryError:
                pass
            # Fuera del except: así el traceback ya no retiene los tensores.
            nucleo.torch.cuda.empty_cache()
            raise nucleo.ErrorModelo("la GPU se quedó sin memoria; baja input-size o cierra otros programas que usen la GPU")
        finally:
            self._en_inferencia -= 1

    def _calentar(self, veces):
        # Formas habituales de la página (640 px de lado largo, horizontal y vertical).
        for h, w in ((480, 640), (640, 360), (360, 640)):
            ok, jpeg = nucleo.cv2.imencode(".jpg", nucleo.np.zeros((h, w, 3), nucleo.np.uint8))
            for _ in range(veces):
                self._trabajo(jpeg.tobytes(), nucleo.NormalizadorEMA(), self.cfg_inferencia())

    def calentar(self, veces=3):
        """Calienta en el mismo hilo del executor que hará la inferencia."""
        self.executor.submit(self._calentar, veces).result()

    def vram(self):
        """Memoria de la GPU en MB (None en CPU)."""
        if self.dispositivo.type != "cuda":
            return None
        libre, total = nucleo.torch.cuda.mem_get_info(self.dispositivo)
        mb = 1024 * 1024
        return {"usada": (total - libre) // mb, "total": total // mb,
                "reservada_torch": nucleo.torch.cuda.memory_reserved(self.dispositivo) // mb}

    def _siguiente(self):
        """Round-robin: la siguiente conexión con frame pendiente."""
        n = len(self.conexiones)
        for i in range(n):
            c = self.conexiones[(self._turno + i) % n]
            if c.pendiente is not None:
                self._turno = (self._turno + i + 1) % max(n, 1)
                return c
        return None

    async def despachador(self):
        loop = asyncio.get_running_loop()
        while True:
            c = self._siguiente()
            if c is None:
                self.hay_trabajo.clear()
                await self.hay_trabajo.wait()
                continue
            id_, t_cliente, jpeg, t_llegada = c.pendiente
            c.pendiente = None
            t_ini = time.perf_counter()
            try:
                salida, tiempos = await loop.run_in_executor(
                    self.executor, self._trabajo, jpeg, c.ema, self.cfg_inferencia())
            except Exception as e:  # noqa: BLE001
                c.errores += 1
                if c.activa:
                    await self._enviar_json(c, {"tipo": "error", "msg": f"fallo al procesar el frame {id_}: {e}", "id": id_})
                continue
            fin = time.perf_counter()
            cola = (t_ini - t_llegada) * 1000
            tiempos["cola"] = cola
            tiempos["servidor_total"] = (fin - t_llegada) * 1000
            c.procesados += 1
            self.total_procesados += 1
            self.suma_inf += tiempos["inf"]
            self.suma_total += tiempos["servidor_total"]
            tiempos["descartados"] = c.descartados
            tiempos["pesos_aleatorios"] = self.pesos_aleatorios
            if c.activa:
                try:
                    await c.ws.send_bytes(protocolo.empaquetar_resultado(id_, t_cliente, tiempos, salida))
                except (ConnectionError, RuntimeError):
                    c.activa = False

    async def _enviar_json(self, c, obj):
        try:
            await c.ws.send_str(json.dumps(obj))
        except (ConnectionError, RuntimeError):
            c.activa = False

    # ---------- manejadores HTTP ----------
    async def ws_handler(self, request):
        ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024, heartbeat=20)
        await ws.prepare(request)
        if len(self.conexiones) >= self.max_clientes:
            await ws.send_str(json.dumps({"tipo": "ocupado", "max_clientes": self.max_clientes}))
            await ws.close()
            return ws
        self._sig_ident += 1
        c = Conexion(ws, self._sig_ident)
        self.conexiones.append(c)
        print(f"[+] cliente {c.ident} conectado desde {request.remote} ({len(self.conexiones)} activos)")
        await ws.send_str(json.dumps({"tipo": "hola", "config": self.cfg, "pesos_aleatorios": self.pesos_aleatorios,
                                      "dispositivo": self.descripcion}))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    await self._recibir_frame(c, msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await self._recibir_texto(c, msg.data)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            c.activa = False
            c.pendiente = None
            if c in self.conexiones:
                self.conexiones.remove(c)
            print(f"[-] cliente {c.ident} desconectado: {c.procesados} procesados, {c.descartados} descartados")
        return ws

    async def _recibir_frame(self, c, datos):
        try:
            id_, t_cliente, jpeg = protocolo.desempaquetar_frame(datos)
        except protocolo.ErrorProtocolo as e:
            await self._enviar_json(c, {"tipo": "error", "msg": str(e)})
            return
        if c.pendiente is not None:
            c.descartados += 1
            self.total_descartados += 1
            await self._enviar_json(c, {"tipo": "descartado", "id": c.pendiente[0]})
        c.pendiente = (id_, t_cliente, jpeg, time.perf_counter())
        self.hay_trabajo.set()

    async def _recibir_texto(self, c, texto):
        try:
            msg = json.loads(texto)
        except json.JSONDecodeError:
            await self._enviar_json(c, {"tipo": "error", "msg": "JSON no válido"})
            return
        if not isinstance(msg, dict) or msg.get("tipo") != "config":
            await self._enviar_json(c, {"tipo": "error", "msg": "mensaje de texto desconocido"})
            return
        cambios, err = self.validar_config(msg)
        if err:
            await self._enviar_json(c, {"tipo": "error", "msg": err})
            return
        self.cfg.update(cambios)
        if cambios:
            print(f"[config] cliente {c.ident}: {cambios}")
        # Se avisa a todos para que sus controles reflejen el estado del servidor.
        for otro in list(self.conexiones):
            await self._enviar_json(otro, {"tipo": "config_ok", "config": self.cfg})

    async def pagina(self, request):
        return web.FileResponse(DIR_ESTATICOS / "index.html")

    async def salud(self, request):
        datos = {
            "ok": True,
            "dispositivo": self.descripcion,
            "config": self.cfg,
            "pesos_aleatorios": self.pesos_aleatorios,
            "modelo_cargado": self.model is not None,
            "clientes": len(self.conexiones),
            "procesados": self.total_procesados,
            "descartados": self.total_descartados,
        }
        vram = self.vram()
        if vram:
            datos["vram_mb"] = vram
        return web.json_response(datos)

    async def certificado_crt(self, request):
        ruta = self.ruta_crt
        if not ruta or not Path(ruta).is_file():
            raise web.HTTPNotFound(text="No hay certificado (servidor sin TLS).")
        return web.FileResponse(ruta, headers={
            "Content-Type": "application/x-x509-ca-cert",
            "Content-Disposition": 'attachment; filename="depth-anything.crt"'})

    # ---------- ciclo de vida ----------
    async def al_iniciar(self, app):
        self.hay_trabajo = asyncio.Event()
        self.tarea = asyncio.create_task(self.despachador())

    async def al_cerrar(self, app):
        self.tarea.cancel()
        try:
            await self.tarea
        except asyncio.CancelledError:
            pass
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.imprimir_resumen()

    def imprimir_resumen(self):
        dur = time.time() - self.t_inicio
        print("\n--- Resumen del servidor ---")
        print(f"Tiempo activo     : {dur:.0f} s")
        print(f"Frames procesados : {self.total_procesados}")
        print(f"Frames descartados: {self.total_descartados}")
        if self.total_procesados:
            print(f"Inferencia media  : {self.suma_inf / self.total_procesados:.1f} ms")
            print(f"Servidor total    : {self.suma_total / self.total_procesados:.1f} ms por frame (incluye cola)")
            print(f"Rendimiento medio : {self.total_procesados / dur:.2f} frames/s")
        print(f"Inferencias simultáneas máximas: {self.max_concurrente}")


@web.middleware
async def sin_cache(request, handler):
    resp = await handler(request)
    if request.path.startswith("/static/") or request.path == "/":
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def crear_app(servidor, ruta_crt=None):
    app = web.Application(middlewares=[sin_cache])
    servidor.ruta_crt = ruta_crt
    app.router.add_get("/", servidor.pagina)
    app.router.add_get("/ws", servidor.ws_handler)
    app.router.add_get("/salud", servidor.salud)
    app.router.add_get("/certificado.crt", servidor.certificado_crt)
    app.router.add_static("/static", DIR_ESTATICOS)
    app.on_startup.append(servidor.al_iniciar)
    app.on_cleanup.append(servidor.al_cerrar)
    return app


def crear_contexto_ssl(crt, key):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(crt), str(key))
    return ctx


def error(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def parsear_args(argv=None):
    p = argparse.ArgumentParser(description="Servidor de profundidad (Depth Anything V2, GPU CUDA) para el celular por WiFi.")
    p.add_argument("--host", default="0.0.0.0", help="interfaz de escucha (def. 0.0.0.0)")
    p.add_argument("--puerto", type=int, default=8443, help="puerto HTTPS (def. 8443)")
    p.add_argument("--input-size", type=int, default=518, help="lado corto de entrada al modelo, múltiplo de 14 (def. 518)")
    p.add_argument("--dispositivo", choices=nucleo.DISPOSITIVOS, default="cuda",
                   help="cuda (def., falla si no hay GPU utilizable), cpu o auto (GPU y si no, CPU con aviso)")
    p.add_argument("--sin-fp16", action="store_true", help="en CUDA, usar fp32 en lugar de fp16")
    p.add_argument("--hilos", type=int, default=os.cpu_count() or 1, help="hilos de CPU para torch, relevante con --dispositivo cpu (def. núcleos)")
    p.add_argument("--modelo", default=nucleo.MODELO_DEF, help="id de Hugging Face o ruta local del modelo")
    p.add_argument("--pesos-aleatorios", action="store_true", help="usar pesos aleatorios (solo pruebas sin internet)")
    p.add_argument("--colormap", choices=nucleo.COLORMAPS, default="inferno", help="mapa de color (def. inferno)")
    p.add_argument("--ema", type=float, default=0.1, help="alpha de suavizado de la normalización (def. 0.1)")
    p.add_argument("--calidad-jpeg", type=int, default=80, help="calidad JPEG del mapa devuelto (def. 80)")
    p.add_argument("--max-clientes", type=int, default=4, help="conexiones simultáneas máximas (def. 4)")
    p.add_argument("--ip", default=None, help="fuerza la IP usada en el certificado y en las URLs impresas")
    p.add_argument("--dir-cert", default=str(DIR / "certs"), help="carpeta del certificado (def. wireless_cuda/certs)")
    a = p.parse_args(argv)
    if a.input_size < 14 or a.input_size % 14 != 0:
        sugerido = max(14, round(a.input_size / 14) * 14)
        error(f"--input-size debe ser un múltiplo de 14 (recibido {a.input_size}). Prueba con {sugerido}.")
    if not 0 < a.ema <= 1:
        error("--ema debe estar en el rango (0, 1].")
    if not 10 <= a.calidad_jpeg <= 100:
        error("--calidad-jpeg debe estar entre 10 y 100.")
    if a.hilos < 1:
        error("--hilos debe ser al menos 1.")
    if a.max_clientes < 1:
        error("--max-clientes debe ser al menos 1.")
    if not 1 <= a.puerto <= 65535:
        error("--puerto debe estar entre 1 y 65535.")
    return a


def imprimir_urls(ips, puerto, forzada):
    print("\nAbre en el celular (misma red WiFi) una de estas direcciones:")
    if forzada:
        probable = forzada
    else:
        probable = next((ip for ip in ips if not certificado.es_dudosa(ip)), ips[0] if ips else None)
    for ip in ips:
        url = f"https://{ip}:{puerto}"
        if ip == probable:
            print(f"  >>> {url}    <-- la más probable (WiFi)")
        elif certificado.es_dudosa(ip):
            print(f"      {url}    (dudosa: suele ser vEthernet/WSL/Hyper-V)")
        else:
            print(f"      {url}")
    if not ips:
        print("  (no se detectó ninguna IP de red; revisa con ipconfig y usa --ip)")
    print("El navegador mostrará un aviso de certificado: acéptalo (ver LEEME.md).\n")


def main(argv=None):
    a = parsear_args(argv)
    torch_mod = nucleo.torch
    torch_mod.set_num_threads(a.hilos)
    try:
        dispositivo = nucleo.elegir_dispositivo(a.dispositivo)  # falla antes de descargar nada
        print(f"Cargando modelo ({'PESOS ALEATORIOS' if a.pesos_aleatorios else a.modelo}) ...")
        modelo = nucleo.cargar_modelo(a.modelo, a.pesos_aleatorios, dispositivo, fp16=not a.sin_fp16)
    except nucleo.ErrorModelo as e:
        error(str(e))

    cfg = {"colormap": a.colormap, "ema": a.ema, "calidad_jpeg": a.calidad_jpeg, "input_size": a.input_size}
    srv = Servidor(cfg, modelo, a.pesos_aleatorios, a.max_clientes)
    if dispositivo.type == "cuda":
        props = torch_mod.cuda.get_device_properties(dispositivo)
        print(f"GPU: {props.name}  VRAM: {props.total_memory / 1024**3:.1f} GB  precisión: {'fp16' if modelo.fp16 else 'fp32'}")
    else:
        print(f"Dispositivo: CPU  precisión: fp32  hilos: {a.hilos}")
    print("Calentando el modelo ...")
    try:
        srv.calentar()
    except Exception as e:  # noqa: BLE001
        error(f"falló el calentamiento del modelo: {e}")

    ips = [a.ip] if a.ip else certificado.detectar_ips()
    crt, key = certificado.asegurar_certificado(a.dir_cert, ips)
    ctx = crear_contexto_ssl(crt, key)

    app = crear_app(srv, crt)

    if a.pesos_aleatorios:
        print("\n" + "!" * 70)
        print("!! ATENCIÓN: PESOS ALEATORIOS. El mapa de profundidad NO tiene sentido;")
        print("!! solo sirve para probar la conexión y medir tiempos.")
        print("!" * 70)
    imprimir_urls(ips, a.puerto, a.ip)
    print(f"Escuchando en {a.host}:{a.puerto}  (input-size {a.input_size}, {srv.descripcion}). Ctrl+C para salir.")
    try:
        web.run_app(app, host=a.host, port=a.puerto, ssl_context=ctx, print=None, handle_signals=True)
    except OSError as e:
        error(f"no se pudo abrir el puerto {a.puerto}: {e}. ¿Hay otro programa usándolo? Prueba con --puerto.")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
