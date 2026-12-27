#!/usr/bin/env python3
"""Cliente simulado: hace lo mismo que la página (un frame en vuelo, 1/FPS, timeout)
leyendo un video o una imagen en lugar de la cámara. Sirve para medir sin celular."""
import argparse
import asyncio
import ssl
import sys
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np

import protocolo

DIR = Path(__file__).resolve().parent
TIMEOUT_S = 12.0
EXT_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLAVES = ["codif", "red", "cola", "decod", "sem", "blind", "dibujo", "cod", "render"]


def error(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


class Fuente:
    """Frames de un video (en bucle), de una imagen fija o sintéticos."""

    def __init__(self, ruta):
        self.cap = None
        self.img = None
        if ruta is None:
            self.img = np.tile(np.linspace(0, 255, 1280, dtype=np.uint8)[None, :, None], (720, 1, 3))
        elif ruta.suffix.lower() in EXT_IMAGEN:
            self.img = cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
            if self.img is None:
                error(f"no se pudo leer la imagen '{ruta}'.")
        else:
            self.cap = cv2.VideoCapture(str(ruta))
            if not self.cap.isOpened():
                error(f"no se pudo abrir el video '{ruta}'.")

    def leer(self):
        if self.cap is None:
            return self.img
        ok, f = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        if not ok:
            error("no se pudo leer ningún frame del video.")
        return f

    def cerrar(self):
        if self.cap is not None:
            self.cap.release()


def buscar_entrada(ruta):
    if ruta:
        p = Path(ruta)
        if not p.is_file():
            error(f"el archivo '{ruta}' no existe.")
        return p
    for c in (DIR / "sample_video.mp4", DIR.parent / "sample_video.mp4"):
        if c.is_file():
            return c
    return None


def parsear_args(argv=None):
    p = argparse.ArgumentParser(description="Cliente simulado del servidor YOLO26 + blind_aid.")
    p.add_argument("--url", default="wss://127.0.0.1:8444/ws", help="URL del WebSocket (def. wss://127.0.0.1:8444/ws)")
    p.add_argument("--entrada", default=None, help="video o imagen (def. sample_video.mp4; si no hay, imagen sintética)")
    p.add_argument("--fps", type=float, default=30.0, help="FPS objetivo de envío (def. 30)")
    p.add_argument("--ancho", type=int, default=960, help="lado largo del frame enviado en px (def. 960)")
    p.add_argument("--calidad", type=int, default=70, help="calidad JPEG de subida (def. 70)")
    p.add_argument("--duracion", type=float, default=20.0, help="segundos de prueba (def. 20)")
    p.add_argument("--clientes", type=int, default=1, help="clientes simultáneos (def. 1)")
    p.add_argument("--ca", default=None, help="certificado del servidor para verificar TLS (p. ej. certs/servidor.crt)")
    p.add_argument("--inseguro", action="store_true", help="no verificar el certificado")
    p.add_argument("--guardar-dir", default=None, help="carpeta donde guardar algunos resultados")
    p.add_argument("--imgsz", type=int, default=None, help="enviar config imgsz al servidor antes de medir")
    p.add_argument("--permitir-api", action="store_true", help="aceptar un servidor en modo api (gasta créditos)")
    a = p.parse_args(argv)
    if a.fps <= 0 or a.duracion <= 0 or a.clientes < 1 or a.ancho < 16:
        error("--fps, --duracion, --clientes y --ancho deben ser positivos.")
    if a.url.startswith("wss://") and not a.ca and not a.inseguro:
        error("para wss:// indica --ca certs/servidor.crt (verifica el certificado) o --inseguro.")
    return a


def contexto_ssl(a):
    if not a.url.startswith("wss://"):
        return None
    if a.inseguro:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    if not Path(a.ca).is_file():
        error(f"no existe el certificado '{a.ca}'. Arranca antes el servidor (lo genera en certs/).")
    return ssl.create_default_context(cafile=a.ca)


class Resultado:
    def __init__(self):
        self.e2e = []
        self.desg = []
        self.enviados = 0
        self.recibidos = 0
        self.descartados = 0
        self.perdidos = 0
        self.bytes_sub = 0
        self.bytes_baj = 0
        self.dispositivo = None
        self.blindaid = None
        self.errores = []


async def cliente(num, a, ruta, ctx, fin, res, guardar):
    fuente = Fuente(ruta)
    periodo = 1.0 / a.fps
    id_sig = 1
    ultimo_envio = -1e9
    try:
        async with aiohttp.ClientSession() as sesion:
            try:
                ws = await sesion.ws_connect(a.url, ssl=ctx if ctx else True, max_msg_size=16 * 1024 * 1024)
            except Exception as e:  # noqa: BLE001
                error(f"no se pudo conectar a {a.url}: {type(e).__name__}: {e}")
            async with ws:
                hola = await ws.receive_json()
                if hola.get("tipo") == "ocupado":
                    res.errores.append(f"cliente {num}: servidor ocupado")
                    return
                res.dispositivo = hola.get("dispositivo")
                res.blindaid = hola.get("blindaid")
                if hola.get("sale_a_roboflow") and not a.permitir_api:
                    res.errores.append("el servidor está en modo api (cada imagen va a Roboflow y gasta créditos); "
                                       "añade --permitir-api si quieres medirlo igualmente")
                    return
                if a.imgsz and num == 0:
                    await ws.send_json({"tipo": "config", "imgsz": a.imgsz})
                while time.perf_counter() < fin:
                    espera = ultimo_envio + periodo - time.perf_counter()
                    if espera > 0:
                        await asyncio.sleep(espera)
                    frame = fuente.leer()
                    t_cap = time.perf_counter()
                    ultimo_envio = t_cap
                    h, w = frame.shape[:2]
                    k = min(1.0, a.ancho / max(h, w))
                    if k < 1.0:
                        frame = cv2.resize(frame, (max(2, round(w * k)), max(2, round(h * k))), interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.calidad])
                    t_codif = (time.perf_counter() - t_cap) * 1000
                    datos = protocolo.empaquetar_frame(id_sig, t_cap * 1000, buf.tobytes())
                    mi_id = id_sig
                    id_sig += 1
                    await ws.send_bytes(datos)
                    res.enviados += 1
                    res.bytes_sub += len(datos)
                    limite = time.perf_counter() + TIMEOUT_S
                    while True:
                        rest = limite - time.perf_counter()
                        if rest <= 0:
                            res.perdidos += 1
                            break
                        try:
                            msg = await ws.receive(timeout=rest)
                        except asyncio.TimeoutError:
                            res.perdidos += 1
                            break
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            t_llegada = time.perf_counter()
                            res.bytes_baj += len(msg.data)
                            id_r, _t, m, jpeg = protocolo.desempaquetar_resultado(msg.data)
                            if id_r != mi_id:
                                continue
                            # Equivale a decodificar y mostrar la imagen en la página.
                            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                            t_fin = time.perf_counter()
                            res.recibidos += 1
                            res.e2e.append((t_fin - t_cap) * 1000)
                            rtt = (t_llegada - t_cap) * 1000 - t_codif
                            desg = {k: m[k] for k in ("cola", "decod", "sem", "blind", "dibujo", "cod")}
                            desg.update(codif=t_codif, red=max(0.0, rtt - m["servidor_total"]),
                                        render=(t_fin - t_llegada) * 1000)
                            res.desg.append(desg)
                            if m.get("aviso") and m["aviso"] not in res.errores:
                                res.errores.append(m["aviso"])
                            if guardar and img is not None and res.recibidos % 10 == 1:
                                ok, salida = cv2.imencode(".jpg", img)
                                salida.tofile(str(guardar / f"c{num}_{mi_id:05d}.jpg"))
                            break
                        elif msg.type == aiohttp.WSMsgType.TEXT:
                            j = msg.json()
                            if j.get("tipo") == "descartado" and j.get("id") == mi_id:
                                res.descartados += 1
                                break
                            if j.get("tipo") == "error":
                                res.errores.append(j.get("msg"))
                                break
                        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR):
                            res.errores.append("conexión cerrada por el servidor")
                            return
    finally:
        fuente.cerrar()


def pct(v, p):
    if not v:
        return float("nan")
    s = sorted(v)
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


def informe(a, resultados, dur):
    print(f"\n--- Resultados ({a.clientes} cliente(s), {dur:.1f} s, fps objetivo {a.fps:g}, envío {a.ancho}px) ---")
    for i, r in enumerate(resultados):
        n = r.recibidos
        print(f"cliente {i}: enviados {r.enviados}, recibidos {n}, descartados {r.descartados}, perdidos {r.perdidos}")
        if r.dispositivo:
            print(f"  servidor en: {r.dispositivo}   blind_aid: {r.blindaid}")
        for e in r.errores:
            print(f"  aviso/error: {e}")
        if n:
            print(f"  FPS: {n / dur:.2f}   E2E ms: p50 {pct(r.e2e, 50):.0f}  p95 {pct(r.e2e, 95):.0f}  máx {max(r.e2e):.0f}")
            medias = {k: sum(d[k] for d in r.desg) / n for k in CLAVES}
            print("  desglose medio ms: " + "  ".join(f"{k} {v:.1f}" for k, v in medias.items()))
            print(f"  subida {r.bytes_sub / 1024 / dur:.0f} KB/s, bajada {r.bytes_baj / 1024 / dur:.0f} KB/s")
    total = sum(r.recibidos for r in resultados)
    print(f"Total: {total / dur:.2f} frames/s procesados entre todos los clientes")


async def principal(a):
    ruta = buscar_entrada(a.entrada)
    ctx = contexto_ssl(a)
    guardar = None
    if a.guardar_dir:
        guardar = Path(a.guardar_dir)
        guardar.mkdir(parents=True, exist_ok=True)
    print(f"Entrada: {ruta or 'imagen sintética (solo sirve para medir tiempos)'}\n"
          f"Conectando a {a.url} con {a.clientes} cliente(s) durante {a.duracion:g} s ...")
    resultados = [Resultado() for _ in range(a.clientes)]
    t0 = time.perf_counter()
    fin = t0 + a.duracion
    tareas = [asyncio.create_task(cliente(i, a, ruta, ctx, fin, resultados[i], guardar)) for i in range(a.clientes)]
    try:
        await asyncio.gather(*tareas)
    except asyncio.CancelledError:
        for t in tareas:
            t.cancel()
        raise
    finally:
        informe(a, resultados, max(time.perf_counter() - t0, 1e-6))


def main(argv=None):
    a = parsear_args(argv)
    try:
        asyncio.run(principal(a))
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")


if __name__ == "__main__":
    main()
