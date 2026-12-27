# INT8 en CPU: Depth Anything V2 Small (resumen)

**Respuesta corta:** sí, INT8 puede mejorar el rendimiento en CPU, pero la ganancia depende mucho de qué instrucciones tenga tu Intel. La mejor opción medida es **OpenVINO INT8 (NNCF)**. Antes de adoptarla hay que validar la calidad con pesos reales en tu laptop, porque aquí no se pudo.

## Qué se midió aquí y qué no
- **CPU del sandbox:** Intel Xeon (Sapphire Rapids), 4 vCPU, con AVX-512 VNNI y AMX-INT8. Es mucho más favorable a INT8 que una laptop típica.
- **Pesos:** aleatorios, porque no hay acceso a Hugging Face.
  - La **latencia** es válida.
  - La **calidad** NO lo es: con pesos aleatorios la salida es casi constante y las métricas solo dan un indicio.
- Para acercarnos a una laptop se limitó el ISA de oneDNN (`ONEDNN_MAX_CPU_ISA`) con dos perfiles:
  - `avx2_vnni`: Core de 12.ª generación o posterior.
  - `avx2`: Core más antiguo.
- Ese límite **solo lo respeta OpenVINO** (verificado en el grafo de ejecución). En torch FP32 se aplica parcialmente (vía MKL). torch dinámico y ONNX Runtime no lo respetan, así que en esos perfiles sus números son optimistas.
- Método igual que el `sweep` del notebook original:
  - Mismos 8 frames, tiempo por frame de pre + inferencia + post, 4 hilos y 3 calentamientos.
  - 5 rondas en el perfil nativo y 3 en los demás.
  - El orden de las variantes rota en cada ronda.

## Resultados: FPS máx (speedup vs PyTorch FP32)
Latencia media y p95 completas en `results/latency_*.csv`.

**Perfil nativo (AVX-512 + AMX), latencia media en ms**

| Variante | 196 | 252 | 308 | 364 | 518 |
|---|---|---|---|---|---|
| PyTorch FP32 (base) | 121 ms · 8.2 FPS | 199 · 5.0 | 285 · 3.5 | 421 · 2.4 | 1103 · 0.9 |
| PyTorch dinámico INT8 | 104 · 9.6 (1.16x) | 171 · 5.9 (1.17x) | 234 · 4.3 (1.22x) | 367 · 2.7 (1.15x) | 928 · 1.1 (1.19x) |
| ONNX Runtime FP32 | 134 · 7.5 (0.91x) | 247 · 4.1 (0.81x) | 460 · 2.2 (0.62x) | 810 · 1.2 (0.52x) | 2727 · 0.4 (0.40x) |
| ORT INT8 dinámico | 103 · 9.7 (1.18x) | 189 · 5.3 (1.05x) | 369 · 2.7 (0.77x) | 665 · 1.5 (0.63x) | 2332 · 0.4 (0.47x) |
| ORT INT8 estático (QDQ) | 117 · 8.6 (1.04x) | 227 · 4.4 (0.88x) | 433 · 2.3 (0.66x) | 795 · 1.3 (0.53x) | 2790 · 0.4 (0.40x) |
| OpenVINO FP32 | 90 · 11.2 (1.36x) | 151 · 6.6 (1.32x) | 246 · 4.1 (1.16x) | 340 · 2.9 (1.24x) | 898 · 1.1 (1.23x) |
| **OpenVINO INT8** | **43 · 23.3 (2.83x)** | **73 · 13.7 (2.73x)** | **110 · 9.1 (2.59x)** | **173 · 5.8 (2.43x)** | **479 · 2.1 (2.30x)** |

**Lo que importa para tu laptop: OpenVINO con el ISA limitado, en FPS máx (speedup)**

| Perfil | Variante | 196 | 252 | 308 | 518 |
|---|---|---|---|---|---|
| avx2_vnni | PyTorch FP32 | 6.1 | 3.8 | 2.8 | 0.7 |
| avx2_vnni | OpenVINO FP32 | 8.8 (1.45x) | 5.4 (1.42x) | 3.2 (1.14x) | 0.8 (1.07x) |
| avx2_vnni | **OpenVINO INT8** | **15.8 (2.60x)** | **7.9 (2.06x)** | **5.2 (1.88x)** | **1.2 (1.73x)** |
| avx2 | PyTorch FP32 | 6.0 | 4.0 | 2.7 | 0.7 |
| avx2 | OpenVINO FP32 | 9.7 (1.61x) | 5.6 (1.42x) | 3.2 (1.16x) | 0.9 (1.19x) |
| avx2 | OpenVINO INT8 | 8.1 (1.34x) | 4.9 (1.23x) | 3.1 (1.15x) | 0.7 (1.00x) |

**Lectura:**
- En CPUs **sin VNNI** (AVX2 puro), INT8 no gana a OpenVINO FP32. En ese caso basta con pasar a OpenVINO FP32.
- **Con VNNI** (Core de 12.ª generación o posterior), OpenVINO INT8 da aproximadamente 2x. Pasa de unos 4 FPS a unos 8 FPS a 252, y de unos 2.8 FPS a unos 5 FPS a 308.
- ONNX Runtime en CPU x86 sale más lento que PyTorch al subir la resolución, así que no es la vía para la laptop.
- La cuantización dinámica de PyTorch da solo un 15–20 %: cuantiza las capas lineales, pero las convoluciones del cabezal DPT siguen en FP32.

## Calidad (salida FP32 vs INT8 con los mismos pesos aleatorios, media de tamaños)
| Variante | Error medio rel. | Correlación | δ1 |
|---|---|---|---|
| ORT FP32 / OpenVINO FP32 (paridad) | <1e-4 | 1.000 | 1.00 |
| PyTorch dinámico INT8 | 0.096 | 0.995 | 0.88 |
| ORT INT8 dinámico | 0.114 | 0.997 | 0.84 |
| ORT INT8 estático | 0.150 | 0.990 | 0.73 |
| OpenVINO INT8 | 0.654 | **0.752** | 0.14 |

Estas cifras **no son concluyentes**. Con pesos aleatorios la salida FP32 apenas varía (desviación de ~5e-6) y la normalización amplifica el ruido. Además, la calibración de OpenVINO INT8 se hizo sobre activaciones sin sentido. Hay que repetirlo con pesos reales (abajo); los modelos INT8 se recalibran solos al exportarlos con `--weights hf`.

## Tamaño en disco
- FP32: unos 95 MB.
- OpenVINO INT8: 26 MB.
- ORT INT8 dinámico: 35 MB.
- ORT INT8 estático: entre 26 y 51 MB, según la resolución.

## Qué correr en tu laptop Intel (con internet)
```bash
pip install -r requirements-int8.txt
python export_models.py --weights hf --sizes 196 252 308 518   # exporta y calibra con pesos reales (~5-10 min)
python bench.py --isa native --weights hf --sizes 196 252 308 518
python quality.py --weights hf --sizes 196 252 308 518          # métricas + results/side_by_side_<size>.png
```
También puedes usar `int8_lab.ipynb`, que hace lo mismo paso a paso.

**Criterio:** adopta OpenVINO INT8 si da al menos 1.3x en FPS frente a OpenVINO FP32, con correlación ≥ 0.99 y δ1 ≥ 0.98, y si las imágenes lado a lado se ven equivalentes. Si la calidad no alcanza, OpenVINO FP32 ya da +15–45 % sin perder nada.

Para saber qué perfil te aplica, mira el modelo de tu CPU (Administrador de tareas → Rendimiento → CPU) o ejecuta `python -c "import openvino as ov; print(ov.Core().get_property('CPU','OPTIMIZATION_CAPABILITIES'))"`. Si aparece `INT8` y tu CPU es de 12.ª generación o posterior, tienes VNNI.

## Ruta futura a móvil (no implementada)
- **ONNX → ONNX Runtime Mobile:** reutiliza `export_models.py`, que genera un ONNX de forma fija con QDQ INT8. Se convierte a formato `.ort`; en Android se ejecuta con XNNPACK o NNAPI y en iOS con CoreML EP. Es la ruta más directa desde lo que ya existe.
- **LiteRT (TFLite)** vía `ai-edge-torch` con cuantización PT2E. Tiene la mejor cobertura en Android.
- **CoreML** (`coremltools`, pesos INT8 o paletizados) para usar el Neural Engine en iPhone.
- **ExecuTorch** con XNNPACK, la vía nativa de PyTorch.
- En móvil conviene una resolución fija de 252 o 308 y un modelo por resolución.

La recomendación es empezar por ONNX QDQ con ORT Mobile, porque el exportador ya está hecho, y medir en el teléfono. Allí sí importan los kernels ARM INT8, que se comportan distinto que en x86.

## Archivos
- `dav2_common.py`: carga del modelo, pre y postprocesado y métricas.
- `export_models.py`: exporta ONNX y OpenVINO y cuantiza.
- `bench.py`: benchmark de latencia.
- `quality.py`: métricas de calidad e imágenes lado a lado.
- `int8_lab.ipynb`
- `results/`: CSV y JSON de esta corrida.
- Los modelos se generan en `models/` y no se incluyen (~1.5 GB en total).
