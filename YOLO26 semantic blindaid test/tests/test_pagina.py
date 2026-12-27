"""Comprobaciones estáticas de la página (sin navegador)."""
import re
from pathlib import Path

ESTATICOS = Path(__file__).resolve().parent.parent / "static"


def _leer(nombre):
    return (ESTATICOS / nombre).read_text(encoding="utf-8")


def test_ids_usados_por_app_js_existen():
    usados = set(re.findall(r'\$\("([^"]+)"\)', _leer("app.js")))
    definidos = set(re.findall(r'\bid="([^"]+)"', _leer("index.html")))
    assert usados and not usados - definidos, usados - definidos


def test_sin_recursos_externos():
    for nombre in ("index.html", "estilo.css"):
        assert not re.search(r"(https?:)?//[\w.-]+\.\w+", _leer(nombre)), nombre
    assert not re.search(r"""["'`](https?|wss?)://[\w.-]+\.\w+""", _leer("app.js"))


def test_sin_inner_html():
    assert "innerHTML" not in _leer("app.js")
