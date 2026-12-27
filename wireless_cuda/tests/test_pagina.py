"""Smoke test de la página con un navegador real (opcional: se omite sin Playwright/navegador)."""
import socket
import subprocess
import sys
import time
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


def test_pagina_muestra_fps(tmp_path):
    puerto = _puerto_libre()
    proc = subprocess.Popen(
        [sys.executable, str(RAIZ / "servidor.py"), "--pesos-aleatorios", "--input-size", "56", "--dispositivo", "cpu",
         "--puerto", str(puerto), "--dir-cert", str(tmp_path), "--ip", "127.0.0.1"],
        cwd=RAIZ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        import urllib.request
        import ssl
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
        args = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--ignore-certificate-errors"]
        with sync_playwright() as p:
            try:
                nav = p.chromium.launch(args=args, channel="chrome")
            except Exception:  # noqa: BLE001
                try:
                    nav = p.chromium.launch(args=args)
                except Exception as e:  # noqa: BLE001
                    pytest.skip(f"no hay navegador disponible para Playwright: {e}")
            pag = nav.new_context(ignore_https_errors=True).new_page()
            errores = []
            pag.on("pageerror", lambda e: errores.append(str(e)))
            pag.goto(f"https://127.0.0.1:{puerto}/")
            assert pag.is_visible("#aviso-pesos")  # aviso rojo de pesos aleatorios
            pag.click("#btn-iniciar")
            pag.wait_for_function("document.getElementById('m-fps').textContent !== '-'", timeout=10000)
            fps = float(pag.text_content("#m-fps"))
            assert fps > 0
            assert "cpu" in pag.text_content("#dispositivo")
            assert pag.text_content("#m-e2e") != "-"
            nav.close()
            assert not errores, errores
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
