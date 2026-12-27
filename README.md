# Depth Anything V2 Small sobre video (CPU)

Prueba de concepto con `depth-anything/Depth-Anything-V2-Small-hf` (ViT-S, ~24.8 M parámetros) en CPU.

## Archivos
- `depth_anything_v2_small_video_cpu.ipynb`: notebook (ya ejecutado, con salidas).
- `sample_video.mp4`: video de ejemplo de 5 s, 640x360 (recorte de `intel-iot-devkit/sample-videos`).
- `outputs/`: videos generados (original | profundidad).

## Requisitos
Python 3.10+, ~2 GB de espacio, conexión a Hugging Face la primera vez (descarga ~100 MB de pesos).

## Cómo correrlo
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers opencv-python-headless matplotlib pillow pandas jupyterlab ipykernel
jupyter lab depth_anything_v2_small_video_cpu.ipynb
```
Edita solo la celda de CONFIGURACIÓN (`VIDEO_PATH`, `TARGET_FPS`, `INPUT_SIZE`, `NUM_THREADS`, `WEBCAM`...). Las rutas son relativas a la carpeta del notebook.

## Resultados medidos (sandbox, CPU de 4 núcleos, sin GPU)
**Importante:** en el sandbox no había acceso a Hugging Face, así que estas mediciones usan la misma arquitectura con **pesos aleatorios**. La latencia es representativa, pero los mapas de profundidad de las salidas guardadas NO son significativos. En tu laptop (con descarga real) los tiempos serán distintos según CPU e hilos.

| INPUT_SIZE | Latencia media (ms) | p95 (ms) | FPS máx |
|---|---|---|---|
| 196 | 109.0 | 157.4 | 9.2 |
| 252 | 156.3 | 179.7 | 6.4 |
| 308 | 243.1 | 286.9 | 4.1 |
| 364 | 286.6 | 309.6 | 3.5 |
| 518 | 782.9 | 817.2 | 1.3 |

- Bucle de video con configuración por defecto (518, TARGET_FPS=5): 1.21 FPS real, no llega al objetivo (~827 ms por frame; inferencia ~816 ms).
- Carga del modelo: ~1.5 s (con pesos aleatorios, sin descarga).
- Mayor resolución que sostiene (p95): 5 FPS -> 252; 10, 15, 24, 30 FPS -> ninguna en este CPU.
