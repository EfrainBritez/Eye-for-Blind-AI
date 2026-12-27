import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def modelo():
    import nucleo
    return nucleo.cargar_modelo(pesos_aleatorios=True, dispositivo="cpu")
