#!/usr/bin/env python3
"""Servidor HTTPS + WebSocket: recibe frames JPEG del celular o la webcam y devuelve el frame anotado
(segmentación YOLO26 Cityscapes + detecciones blind_aid).

Una sola inferencia a la vez en todo el servidor; cada conexión tiene una ranura
«pendiente» (el frame nuevo reemplaza al pendiente y se avisa con «descartado»).
"""
import argparse
import asyncio
import json
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import WSMsgType, web

import argumentos
import certificado
import modelos
import nucleo
import protocolo

DIR = Path(__file__).resolve().parent
DIR_ESTATICOS = DIR / "static"
PUERTO_DEF = 8444


class Conexion:
    """Estado por conexión WebSocket."""

    def __init__(self, ws, ident):
        self.ws = ws
        self.ident = ident
        self.pendiente = None  # (id, t_cliente, jpeg, t_llegada)
        self.descartados = 0
        self.procesados = 0
        self.errores = 0
        self.activa = True


class Servidor:
    def __init__(self, cfg, semantico, blindaid, dispositivo="cpu", descripcion="cpu fp32", max_clientes=4):
        self.cfg = dict(cfg)  # capa_sem, capa_blind, alfa, conf, imgsz, calidad_jpeg
        self.semantico = semantico
        self.blindaid = blindaid
        self.dispositivo = dispositivo
        self.descripcion = descripcion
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

    @property
    def sale_a_roboflow(self):
        return self.blindaid.nombre_modo == "api"

    # ---------- configuración ----------
    def validar_config(self, msg):
        """Devuelve (cambios, error)."""
        cambios = {}
        for clave in ("capa_sem", "capa_blind"):
            if clave in msg:
                if not isinstance(msg[clave], bool):
                    return None, f"{clave} debe ser verdadero o falso"
                cambios[clave] = msg[clave]
        for clave, minimo, maximo in (("alfa", 0.0, 1.0), ("conf", 0.05, 0.95)):
            if clave in msg:
                try:
                    v = float(msg[clave])
                except (TypeError, ValueError):
                    return None, f"{clave} debe ser un número"
                if not minimo <= v <= maximo:
                    return None, f"{clave} debe estar entre {minimo} y {maximo}"
                cambios[clave] = v
        if "imgsz" in msg:
            if msg["imgsz"] not in nucleo.IMGSZ_OPCIONES:
                return None, f"imgsz debe ser uno de {', '.join(map(str, nucleo.IMGSZ_OPCIONES))}"
            cambios["imgsz"] = int(msg["imgsz"])
        if "calidad_jpeg" in msg:
            try:
                v = int(msg["calidad_jpeg"])
            except (TypeError, ValueError, OverflowError):
                return None, "calidad_jpeg debe ser un entero"
            if not 10 <= v <= 100:
                return None, "calidad_jpeg debe estar entre 10 y 100"
            cambios["calidad_jpeg"] = v
        return cambios, None

    # ---------- inferencia ----------
    def _trabajo(self, jpeg, cliente, cfg):
        """Se ejecuta en el hilo único del executor."""
        self._en_inferencia += 1
        self.max_concurrente = max(self.max_concurrente, self._en_inferencia)
        try:
            try:
                return nucleo.procesar_frame(jpeg, self.semantico, self.blindaid, cfg, cliente)
            except Exception as e:
                if not modelos.es_sin_memoria(e):
                    raise
            # Fuera del except: así el traceback ya no retiene los tensores.
            modelos.vaciar_cache_gpu()
            raise modelos.ErrorModelo("la GPU se quedó sin memoria; baja imgsz o cierra otros programas que usen la GPU")
        finally:
            self._en_inferencia -= 1

    def calentar(self):
        """Calienta en el mismo hilo del executor que hará la inferencia (sin llamar a la API)."""
        self.executor.submit(argumentos.calentar, self.semantico, self.blindaid, self.cfg["imgsz"]).result()

    def vram(self):
        """Memoria de la GPU en MB (None en CPU)."""
        if not self.dispositivo.startswith("cuda"):
            return None
        import torch
        libre, total = torch.cuda.mem_get_info(self.dispositivo)
        mb = 1024 * 1024
        return {"usada": (total - libre) // mb, "total": total // mb,
                "reservada_torch": torch.cuda.memory_reserved(self.dispositivo) // mb}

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
                salida, metricas = await loop.run_in_executor(
                    self.executor, self._trabajo, jpeg, c.ident, dict(self.cfg))
            except Exception as e:  # noqa: BLE001
                c.errores += 1
                if c.activa:
                    await self._enviar_json(c, {"tipo": "error", "id": id_,
                                                "msg": f"fallo al procesar el frame {id_}: {modelos.limpiar_clave(e)}"})
                continue
            fin = time.perf_counter()
            metricas["cola"] = (t_ini - t_llegada) * 1000
            metricas["servidor_total"] = (fin - t_llegada) * 1000
            metricas["descartados"] = c.descartados
            c.procesados += 1
            self.total_procesados += 1
            self.suma_inf += metricas["inf"]
            self.suma_total += metricas["servidor_total"]
            if c.activa:
                try:
                    await c.ws.send_bytes(protocolo.empaquetar_resultado(id_, t_cliente, metricas, salida))
                except (ConnectionError, RuntimeError):
                    c.activa = False

    async def _enviar_json(self, c, obj):
        try:
            await c.ws.send_str(json.dumps(obj))
        except (ConnectionError, RuntimeError):
            c.activa = False

    # ---------- manejadores HTTP ----------
    def mensaje_hola(self):
        return {"tipo": "hola", "config": self.cfg, "dispositivo": self.descripcion,
                "blindaid": self.blindaid.nombre_modo, "sale_a_roboflow": self.sale_a_roboflow,
                "colores_semantica": nucleo.colores_semantica(self.semantico.nombres)}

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
        await ws.send_str(json.dumps(self.mensaje_hola()))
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
            self.blindaid.olvidar(c.ident)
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
            "blindaid": self.blindaid.nombre_modo,
            "sale_a_roboflow": self.sale_a_roboflow,
            "clientes": len(self.conexiones),
            "procesados": self.total_procesados,
            "descartados": self.total_descartados,
        }
        if self.sale_a_roboflow:
            datos["api"] = {"enviadas": self.blindaid.enviadas, "maximo": self.blindaid.maximo,
                            "agotada": self.blindaid.agotada}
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
            "Content-Disposition": 'attachment; filename="yolo26-blindaid.crt"'})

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
            print(f"Inferencia media  : {self.suma_inf / self.total_procesados:.1f} ms (semántica + blind_aid)")
            print(f"Servidor total    : {self.suma_total / self.total_procesados:.1f} ms por frame (incluye cola)")
            print(f"Rendimiento medio : {self.total_procesados / dur:.2f} frames/s")
        if self.sale_a_roboflow:
            print(f"Imágenes enviadas a Roboflow: {self.blindaid.enviadas}")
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
    p = argparse.ArgumentParser(description="Servidor YOLO26 semántico + blind_aid para celular o webcam.")
    p.add_argument("--host", default="0.0.0.0", help="interfaz de escucha (def. 0.0.0.0)")
    p.add_argument("--puerto", type=int, default=PUERTO_DEF, help=f"puerto HTTPS (def. {PUERTO_DEF})")
    argumentos.agregar_args_modelo(p)
    p.add_argument("--calidad-jpeg", type=int, default=80, help="calidad JPEG del resultado (def. 80)")
    p.add_argument("--max-clientes", type=int, default=4, help="conexiones simultáneas máximas (def. 4)")
    p.add_argument("--ip", default=None, help="fuerza la IP usada en el certificado y en las URLs impresas")
    p.add_argument("--dir-cert", default=str(DIR / "certs"), help="carpeta del certificado (def. certs)")
    a = p.parse_args(argv)
    err = argumentos.validar_args_modelo(a)
    if err:
        error(err)
    if not 10 <= a.calidad_jpeg <= 100:
        error("--calidad-jpeg debe estar entre 10 y 100.")
    if a.max_clientes < 1:
        error("--max-clientes debe ser al menos 1.")
    if not 1 <= a.puerto <= 65535:
        error("--puerto debe estar entre 1 y 65535.")
    return a


def imprimir_urls(ips, puerto, forzada):
    print(f"\nWebcam de ESTE PC: abre  https://localhost:{puerto}")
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
    print("Cargando modelos ...")
    try:
        dispositivo, semantico, blindaid = argumentos.cargar_modelos(a)
    except modelos.ErrorModelo as e:
        error(str(e))

    fp16 = not a.sin_fp16 and dispositivo.startswith("cuda")
    cfg = {"capa_sem": True, "capa_blind": blindaid.nombre_modo != "no", "alfa": a.alfa, "conf": a.conf,
           "imgsz": a.imgsz, "calidad_jpeg": a.calidad_jpeg}
    srv = Servidor(cfg, semantico, blindaid, dispositivo, modelos.describir_dispositivo(dispositivo, fp16),
                   a.max_clientes)
    print(f"Dispositivo: {srv.descripcion}   blind_aid: modo {blindaid.nombre_modo}")
    print("Calentando los modelos ...")
    try:
        srv.calentar()
    except Exception as e:  # noqa: BLE001
        error(f"falló el calentamiento de los modelos: {type(e).__name__}: {modelos.limpiar_clave(e)}")

    ips = [a.ip] if a.ip else certificado.detectar_ips()
    crt, key = certificado.asegurar_certificado(a.dir_cert, ips)
    ctx = crear_contexto_ssl(crt, key)

    app = crear_app(srv, crt)

    if srv.sale_a_roboflow:
        print("\n" + "!" * 70)
        print("!! MODO API: las imágenes SALEN de este PC hacia Roboflow y gastan créditos.")
        print(f"!! Máximo en esta ejecución: {a.api_max} imágenes, una cada {a.api_cada_ms} ms como mucho.")
        print("!" * 70)
    imprimir_urls(ips, a.puerto, a.ip)
    print(f"Escuchando en {a.host}:{a.puerto}  (imgsz {a.imgsz}, {srv.descripcion}). Ctrl+C para salir.")
    try:
        web.run_app(app, host=a.host, port=a.puerto, ssl_context=ctx, print=None, handle_signals=True)
    except OSError as e:
        error(f"no se pudo abrir el puerto {a.puerto}: {e}. ¿Hay otro programa usándolo? Prueba con --puerto.")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
