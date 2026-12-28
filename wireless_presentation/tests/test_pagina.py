"""Smoke test de la página con un navegador real (opcional: se omite sin Playwright/navegador)."""
import os
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


def _puerto_libre():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


ARGS_NAVEGADOR = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--ignore-certificate-errors"]


@contextmanager
def _servidor(tmp_path):
    puerto = _puerto_libre()
    proc = subprocess.Popen(
        [sys.executable, str(RAIZ / "servidor.py"), "--pesos-aleatorios", "--input-size", "56", "--dispositivo", "cpu",
         "--puerto", str(puerto), "--dir-cert", str(tmp_path), "--ip", "127.0.0.1", "--sin-abrir"],
        cwd=RAIZ, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        for _ in range(120):
            try:
                urllib.request.urlopen(f"https://127.0.0.1:{puerto}/salud", context=ctx, timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            pytest.fail("el servidor no arrancó")
        yield puerto
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _lanzar(p):
    """Chrome instalado, el Chromium de Playwright o el indicado en CHROMIUM_PATH; si no hay, se omite."""
    intentos = [{"channel": "chrome"}, {}]
    if os.environ.get("CHROMIUM_PATH"):
        intentos.insert(0, {"executable_path": os.environ["CHROMIUM_PATH"]})
    for extra in intentos:
        try:
            return p.chromium.launch(args=ARGS_NAVEGADOR, **extra)
        except Exception as e:  # noqa: BLE001
            fallo = e
    pytest.skip(f"no hay navegador disponible para Playwright: {fallo}")


def _abrir(nav, url, errores, **contexto):
    pag = nav.new_context(ignore_https_errors=True, **contexto).new_page()
    pag.on("pageerror", lambda e: errores.append(str(e)))
    pag.goto(url)
    return pag


def test_pagina_muestra_fps(tmp_path):
    with _servidor(tmp_path) as puerto, sync_playwright() as p:
        nav = _lanzar(p)
        errores = []
        pag = _abrir(nav, f"https://127.0.0.1:{puerto}/", errores)
        assert pag.is_visible("#aviso-pesos")  # aviso rojo de pesos aleatorios
        pag.click("#btn-iniciar")
        pag.wait_for_function("document.getElementById('m-fps').textContent !== '-'", timeout=10000)
        fps = float(pag.text_content("#m-fps"))
        assert fps > 0
        assert "cpu" in pag.text_content("#dispositivo")
        assert pag.text_content("#m-e2e") != "-"
        nav.close()
        assert not errores, errores


def test_visor_muestra_camara_y_profundidad(tmp_path):
    with _servidor(tmp_path) as puerto, sync_playwright() as p:
        nav = _lanzar(p)
        errores = []
        base = f"https://127.0.0.1:{puerto}"
        visor = _abrir(nav, base + "/visor", errores, viewport={"width": 1366, "height": 768})
        visor.wait_for_selector("#espera-url:visible", timeout=10000)
        assert "Esperando la cámara" in visor.text_content("#espera-titulo")
        assert visor.text_content("#espera-url") == base
        assert visor.is_visible("#aviso-pesos")

        celular = _abrir(nav, base + "/", errores)
        celular.click("#btn-iniciar")
        visor.wait_for_function("document.getElementById('m-fps').textContent !== '-'", timeout=20000)
        assert float(visor.text_content("#m-fps")) > 0
        assert not visor.is_visible("#espera")
        for lienzo in ("c-original", "c-profundidad"):
            assert visor.evaluate(f"document.getElementById('{lienzo}').width") > 0
            assert visor.is_visible(f"#{lienzo}")
        assert visor.text_content("#m-entrada") == "56"
        assert "cpu" in visor.text_content("#m-dispositivo")
        for ancho, alto in ((1366, 768), (1920, 1080)):
            visor.set_viewport_size({"width": ancho, "height": alto})
            medidas = visor.evaluate("[document.documentElement.scrollWidth, document.documentElement.scrollHeight, "
                                     "document.querySelector('footer').getBoundingClientRect().bottom]")
            assert medidas[0] <= ancho and medidas[1] <= alto and medidas[2] <= alto + 1, medidas
        if os.environ.get("CAPTURA_VISOR"):
            visor.screenshot(path=os.environ["CAPTURA_VISOR"])

        celular.context.close()  # sin frames: vuelve a la pantalla de espera
        visor.wait_for_selector("#espera", state="visible", timeout=10000)
        assert visor.evaluate("document.getElementById('c-original').width") == 0
        nav.close()
        assert not errores, errores
