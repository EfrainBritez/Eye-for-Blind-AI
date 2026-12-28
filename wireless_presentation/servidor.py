#!/usr/bin/env python3
"""Versión CUDA (GPU NVIDIA). Servidor HTTPS + WebSocket: recibe frames JPEG del celular y devuelve el mapa de profundidad.

Una sola inferencia a la vez en todo el servidor; cada conexión tiene una ranura
«pendiente» (el frame nuevo reemplaza al pendiente y se avisa con «descartado»).

Además, el monitor de la PC muestra en /visor la cámara junto a la profundidad. Cada visor
tiene su propia ranura y su tarea emisora: un visor lento nunca frena al celular ni a la
inferencia. Por defecto el visor solo se sirve a la propia PC (ver --visor-en-red).
"""
import argparse
import asyncio
import ipaddress
import json
import os
import ssl
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

import certificado
import nucleo
import protocolo

DIR = Path(__file__).resolve().parent
DIR_ESTATICOS = DIR / "static"
CAMPOS_CONFIG = ("colormap", "ema", "calidad_jpeg", "input_size")
MAX_VISORES = 4
INACTIVIDAD_FUENTE = 2.0  # s sin frames antes de que el visor pase a otro celular
TEXTO_SOLO_LOCAL = ("El visor muestra la cámara y por defecto solo se puede abrir en la propia PC del servidor "
                    "(https://localhost:PUERTO/visor). Para permitirlo desde otros equipos de la red, "
                    "arranca el servidor con --visor-en-red.")


def _ip_normalizada(texto):
    ip = ipaddress.ip_address(texto.split("%")[0])
    return getattr(ip, "ipv4_mapped", None) or ip


def es_local(request):
    """True si la petición viene de la propia PC (loopback o la misma IP del socket del servidor)."""
    try:
        remota = _ip_normalizada(request.remote or "")
        if remota.is_loopback:
            return True
        sock = request.transport.get_extra_info("sockname") if request.transport else None
        return bool(sock) and remota == _ip_normalizada(sock[0])
    except ValueError:
        return False


def origen_ajeno(request):
    """True si hay cabecera Origin y no es la de este servidor (otra web abierta en el navegador)."""
    origen = request.headers.get("Origin")
    if origen is None:
        return False
    return urlsplit(origen).netloc.lower() != request.host.lower()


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
        self.t_procesado = 0.0


class Visor:
    """Monitor conectado a /ws_visor. Solo guarda lo último: lo nuevo reemplaza a lo viejo."""

    def __init__(self, ws, transporte):
        self.ws = ws
        self.transporte = transporte
        self.pendiente = None  # bytes del último frame
        self.estado = None  # texto JSON del último aviso de estado
        self.evento = asyncio.Event()
        self.tarea = None

    async def emitir(self):
        """Única tarea que escribe en el websocket del visor (tras el «hola»)."""
        try:
            while True:
                await self.evento.wait()
                self.evento.clear()
                estado, self.estado = self.estado, None
                datos, self.pendiente = self.pendiente, None
                if estado is not None:
                    await self.ws.send_str(estado)
                if datos is not None:
                    await self.ws.send_bytes(datos)
        except (ConnectionError, RuntimeError):
            pass

    async def cerrar(self):
        if self.tarea:
            self.tarea.cancel()
        try:
            await asyncio.wait_for(self.ws.close(), 1)
        except (asyncio.TimeoutError, ConnectionError, RuntimeError):
            if self.transporte:
                self.transporte.abort()


class Servidor:
    def __init__(self, cfg, modelo, pesos_aleatorios, max_clientes=4, visor_en_red=False):
        self.cfg = dict(cfg)  # colormap, ema, calidad_jpeg, input_size
        self.model, self.mean, self.std = modelo.model, modelo.mean, modelo.std
        self.dispositivo = modelo.dispositivo
        self.descripcion = modelo.descripcion()
        self.pesos_aleatorios = pesos_aleatorios
        self.max_clientes = max_clientes
        self.conexiones = []
        self.visores = []
        self.visor_en_red = visor_en_red
        self.fuente = None  # ident de la conexión que se muestra en los visores
        self.urls = []  # direcciones para el celular, la más probable primero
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

    # ---------- visores ----------
    def _elegir_fuente(self, c):
        """Devuelve True si los frames de c son los que deben verse en los visores."""
        ahora = time.monotonic()
        c.t_procesado = ahora
        actual = next((x for x in self.conexiones if x.ident == self.fuente), None)
        # Con un frame pendiente sigue activa, aunque la inferencia sea tan lenta que pasen los segundos.
        if actual is None or (actual.pendiente is None and ahora - actual.t_procesado > INACTIVIDAD_FUENTE):
            self.fuente = c.ident
        return c.ident == self.fuente

    def publicar(self, c, id_, tiempos, cfg, original, profundidad):
        """Deja el frame en la ranura de cada visor; no espera a nadie."""
        if not self._elegir_fuente(c) or not self.visores:
            return
        meta = {**tiempos, "cliente": c.ident,
                "config": {"input_size": cfg["input_size"], "colormap": cfg["colormap"]}}
        datos = protocolo.empaquetar_visor(id_, meta, original, profundidad)
        for v in self.visores:
            v.pendiente = datos
            v.evento.set()

    def _avisar_visores(self):
        texto = json.dumps({"tipo": "estado", "clientes": len(self.conexiones)})
        for v in self.visores:
            v.estado = texto
            v.evento.set()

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
            cfg = self.cfg_inferencia()
            try:
                salida, tiempos = await loop.run_in_executor(self.executor, self._trabajo, jpeg, c.ema, cfg)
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
                # Antes del envío al celular: un celular lento no retrasa el monitor.
                self.publicar(c, id_, tiempos, cfg, jpeg, salida)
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
        self._avisar_visores()
        try:
            await ws.send_str(json.dumps({"tipo": "hola", "config": self.cfg,
                                          "pesos_aleatorios": self.pesos_aleatorios,
                                          "dispositivo": self.descripcion}))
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
            if self.fuente == c.ident:
                self.fuente = None
            self._avisar_visores()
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

    def _comprobar_visor(self, request):
        if not self.visor_en_red and not es_local(request):
            raise web.HTTPForbidden(text=TEXTO_SOLO_LOCAL)

    async def ws_visor(self, request):
        self._comprobar_visor(request)
        if origen_ajeno(request):
            raise web.HTTPForbidden(text="Origin no permitido: el visor solo se usa desde la página de este servidor.")
        # Sin compresión: el contenido son JPEG y comprimirlos solo gasta CPU.
        ws = web.WebSocketResponse(heartbeat=20, compress=False)
        await ws.prepare(request)
        if len(self.visores) >= MAX_VISORES:
            await ws.send_str(json.dumps({"tipo": "ocupado", "max_visores": MAX_VISORES}))
            await ws.close()
            return ws
        v = Visor(ws, request.transport)
        self.visores.append(v)
        print(f"[+] visor conectado desde {request.remote} ({len(self.visores)} activos)")
        try:
            await ws.send_str(json.dumps({"tipo": "hola", "config": self.cfg,
                                          "pesos_aleatorios": self.pesos_aleatorios,
                                          "dispositivo": self.descripcion,
                                          "clientes": len(self.conexiones), "urls": self.urls}))
            v.tarea = asyncio.create_task(v.emitir())
            async for msg in ws:  # el visor solo mira: se ignora lo que mande
                if msg.type == WSMsgType.ERROR:
                    break
        finally:
            if v.tarea:
                v.tarea.cancel()
            self.visores.remove(v)
            print("[-] visor desconectado")
        return ws

    async def pagina(self, request):
        return web.FileResponse(DIR_ESTATICOS / "index.html")

    async def pagina_visor(self, request):
        self._comprobar_visor(request)
        return web.FileResponse(DIR_ESTATICOS / "visor.html")

    async def salud(self, request):
        datos = {
            "ok": True,
            "dispositivo": self.descripcion,
            "config": self.cfg,
            "pesos_aleatorios": self.pesos_aleatorios,
            "modelo_cargado": self.model is not None,
            "clientes": len(self.conexiones),
            "visores": len(self.visores),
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

    async def al_apagar(self, app):
        """Cierra los websockets abiertos para que Ctrl+C no se quede esperando."""
        cierres = [v.cerrar() for v in list(self.visores)]
        cierres += [asyncio.wait_for(c.ws.close(), 1) for c in list(self.conexiones)]
        await asyncio.gather(*cierres, return_exceptions=True)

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
    if request.path.startswith("/static/") or request.path in ("/", "/visor"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def crear_app(servidor, ruta_crt=None):
    app = web.Application(middlewares=[sin_cache])
    servidor.ruta_crt = ruta_crt
    app.router.add_get("/", servidor.pagina)
    app.router.add_get("/ws", servidor.ws_handler)
    app.router.add_get("/visor", servidor.pagina_visor)
    app.router.add_get("/ws_visor", servidor.ws_visor)
    app.router.add_get("/salud", servidor.salud)
    app.router.add_get("/certificado.crt", servidor.certificado_crt)
    app.router.add_static("/static", DIR_ESTATICOS)
    app.on_startup.append(servidor.al_iniciar)
    app.on_shutdown.append(servidor.al_apagar)
    app.on_cleanup.append(servidor.al_cerrar)
    return app


def crear_contexto_ssl(crt, key):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(crt), str(key))
    return ctx


def direccion_local(host):
    """(nombre para la URL del visor, dirección para comprobar que el servidor ya escucha)."""
    if host in ("0.0.0.0", "127.0.0.1", "localhost"):
        return "localhost", "127.0.0.1"
    if host == "::":
        return "localhost", "::1"
    return (f"[{host}]" if ":" in host else host), host


def abrir_al_escuchar(app, host, puerto, url):
    """Abre el navegador de la PC en el visor cuando el puerto ya acepta conexiones."""
    def abrir():
        try:
            webbrowser.open(url)
        except Exception as e:  # noqa: BLE001
            print(f"AVISO: no se pudo abrir el navegador ({e}). Abre a mano {url}")

    async def esperar():
        for _ in range(50):
            # La pausa previa evita abrir nada si el puerto está ocupado y run_app va a fallar.
            await asyncio.sleep(0.2)
            try:
                _, escritor = await asyncio.open_connection(host, puerto)
            except OSError:
                continue
            escritor.close()
            threading.Thread(target=abrir, daemon=True).start()
            return

    async def contexto(_app):
        tarea = asyncio.create_task(esperar())
        yield
        tarea.cancel()

    app.cleanup_ctx.append(contexto)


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
    p.add_argument("--dir-cert", default=str(DIR / "certs"), help="carpeta del certificado (def. wireless_presentation/certs)")
    p.add_argument("--visor-en-red", action="store_true",
                   help="permite abrir /visor (la cámara en vivo) desde otros equipos de la red (def. solo esta PC)")
    p.add_argument("--sin-abrir", action="store_true", help="no abrir solo el navegador de esta PC en el visor")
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


def ip_probable(ips, forzada):
    if forzada:
        return forzada
    return next((ip for ip in ips if not certificado.es_dudosa(ip)), ips[0] if ips else None)


def urls_celular(ips, puerto, forzada):
    """Direcciones para el celular, la más probable primero y las dudosas al final."""
    probable = ip_probable(ips, forzada)
    orden = sorted(ips, key=lambda ip: (ip != probable, certificado.es_dudosa(ip)))
    return [f"https://{ip}:{puerto}" for ip in orden]


def imprimir_urls(ips, puerto, forzada):
    print("\nAbre en el celular (misma red WiFi) una de estas direcciones:")
    probable = ip_probable(ips, forzada)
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
    srv = Servidor(cfg, modelo, a.pesos_aleatorios, a.max_clientes, a.visor_en_red)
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
    srv.urls = urls_celular(ips, a.puerto, a.ip)
    nombre_local, ip_local = direccion_local(a.host)
    url_visor = f"https://{nombre_local}:{a.puerto}/visor"
    if not a.sin_abrir:
        abrir_al_escuchar(app, ip_local, a.puerto, url_visor)

    if a.pesos_aleatorios:
        print("\n" + "!" * 70)
        print("!! ATENCIÓN: PESOS ALEATORIOS. El mapa de profundidad NO tiene sentido;")
        print("!! solo sirve para probar la conexión y medir tiempos.")
        print("!" * 70)
    imprimir_urls(ips, a.puerto, a.ip)
    print(f"Visor para el monitor de esta PC: {url_visor}")
    if a.visor_en_red:
        print("AVISO: --visor-en-red activo: cualquiera en la red puede ver la cámara en /visor.")
    print(f"Escuchando en {a.host}:{a.puerto}  (input-size {a.input_size}, {srv.descripcion}). Ctrl+C para salir.")
    try:
        web.run_app(app, host=a.host, port=a.puerto, ssl_context=ctx, print=None, handle_signals=True)
    except OSError as e:
        error(f"no se pudo abrir el puerto {a.puerto}: {e}. ¿Hay otro programa usándolo? Prueba con --puerto.")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
