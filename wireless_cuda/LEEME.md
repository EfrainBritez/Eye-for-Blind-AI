# Profundidad en vivo desde el celular, versión CUDA (NVIDIA, p. ej. RTX 5060)

Igual que `wireless/`, pero el modelo (Depth Anything V2 Small) y el postproceso corren en la GPU en fp16.
El celular captura la cámara en el navegador, envía los frames por WiFi a tu PC con Windows y recibe el mapa de
profundidad. La CPU sigue haciendo el JPEG, el redimensionado de entrada y el colormap (OpenCV).
Esta carpeta es autocontenida y no depende de `wireless/`.

**Todavía no se ha ejecutado en ninguna GPU** (ver «Qué no se probó»).

## Instalación (PowerShell)

Necesitas Windows, Python 3.10 o superior, el driver NVIDIA actualizado (`nvidia-smi` debe mostrar la GPU) e internet.
Usa un venv propio, distinto del de `wireless/`. Desde esta carpeta:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-cuda.txt
python verificar_cuda.py
```

El orden importa: primero torch con CUDA y después el resto. No hace falta instalar el CUDA Toolkit aparte.
Si PowerShell bloquea la activación: `Set-ExecutionPolicy -Scope Process Bypass`.

`verificar_cuda.py` muestra la versión de torch y CUDA, la GPU, si incluye `sm_120` (la serie RTX 50), hace una
operación real y mide la latencia media/p95 del modelo a 252, 392 y 518 en fp16 y fp32. Si algo falla, lo dice y
sale con código distinto de 0. La primera vez descarga ~100 MB de pesos; con `--pesos-aleatorios` no descarga nada
(la velocidad es la misma).

## Arrancar

```powershell
python servidor.py
```

Debe imprimir `GPU: ... VRAM: ... precisión: fp16`. Si no puede usar la GPU, **termina con un error**; nunca pasa a
CPU sin avisar. Luego imprime las URLs (`https://192.168.x.x:8443`).

## Celular, certificado y firewall

1. PC y celular en la **misma red WiFi**. Abre en el celular la URL marcada con `>>>` (si no es la correcta, mira
   `ipconfig` y usa `--ip`).
2. Acepta el aviso del certificado autofirmado. Chrome Android: «Configuración avanzada» → «Acceder a …».
   Safari iOS: «Mostrar detalles» → «visitar este sitio web». Si iOS no deja usar la cámara, abre
   `https://IP:8443/certificado.crt`, instala el perfil (Ajustes → General → VPN y gestión de dispositivos) y
   actívalo en Ajustes → General → Información → Ajustes de confianza de certificados.
3. Pulsa **Iniciar** y permite la cámara. Debajo de la página aparece el dispositivo del servidor.
4. Firewall de Windows: permite el acceso en **redes privadas**, o (PowerShell como administrador):

```powershell
netsh advfirewall firewall add rule name="DepthAnything 8443" dir=in action=allow protocol=TCP localport=8443 profile=private
```

`wireless/` y `wireless_cuda/` usan el mismo puerto por defecto: no los arranques a la vez (o usa `--puerto`).

## Parámetros

| Parámetro | Defecto | Notas |
|---|---|---|
| `--dispositivo` | cuda | `cuda`, `cpu` o `auto` (GPU y, si no se puede, CPU con aviso) |
| `--sin-fp16` | no | usa fp32 en la GPU |
| `--input-size` | 518 | múltiplo de 14; menor = más rápido y menos detalle. Se cambia desde la página |
| `--hilos` | núcleos | hilos de CPU de torch (importa sobre todo con `--dispositivo cpu`) |
| `--puerto` / `--host` | 8443 / 0.0.0.0 | |
| `--modelo` | Depth-Anything-V2-Small-hf | id de Hugging Face o ruta local |
| `--pesos-aleatorios` | no | solo pruebas: el mapa no tiene sentido |
| `--colormap`, `--ema`, `--calidad-jpeg` | inferno, 0.1, 80 | se cambian desde la página |
| `--max-clientes` | 4 | se hace una sola inferencia a la vez |
| `--ip`, `--dir-cert` | auto, `certs/` | |

En la página: FPS objetivo 1-60 (defecto 30), resolución de captura, lado largo de envío, calidad JPEG, cámara.
Solo hay un frame en vuelo, así que el FPS real está limitado por el tiempo total de ida y vuelta (WiFi incluida),
no solo por la GPU. Muchas cámaras de celular entregan 30 FPS: pedir más puede no aportar nada.

`https://IP:8443/salud` devuelve el dispositivo y la VRAM usada (`vram_mb.usada` incluye otros programas).

Los percentiles de normalización se calculan a la resolución del modelo (en la GPU), no a la del frame como en
`depth_camara_vivo.py`; los colores pueden diferir levemente.

## Sin celular y pruebas

Con el servidor en marcha (usa `..\sample_video.mp4`, o `--video RUTA`):

```powershell
python cliente_simulado.py --ca certs/servidor.crt --duracion 20
python -m pytest -q
```

Las pruebas usan CPU y pesos aleatorios; la de GPU se omite si no hay CUDA. La de la página necesita Playwright y un
navegador.

## Problemas típicos

- **«CUDA de compilación: ninguna» / versión `+cpu`**: se instaló torch de CPU.
  `pip uninstall -y torch torchvision` y vuelve a instalar desde el índice `cu128`.
- **`no kernel image is available` o aviso de que `sm_120` no es compatible**: torch demasiado antiguo para la
  serie RTX 50. Reinstala desde `cu128`.
- **`is_available()` es False con torch `+cu128`**: driver NVIDIA viejo o GPU no detectada. Actualiza el driver y
  revisa `nvidia-smi`. En portátiles, comprueba que la GPU NVIDIA esté activa.
- **Sin memoria en la GPU (OOM)**: la página muestra el error y el servidor sigue. Baja `input-size` y cierra juegos
  u otros programas que usen la GPU.
- **El primer frame tras cambiar input-size o la forma de la imagen tarda más**: es normal (cuDNN se ajusta).
- **No carga en el celular**: misma WiFi (no invitados ni datos móviles), firewall, VPN desactivada, IP correcta.

## Qué no se probó

Desarrollado y probado en un contenedor Linux **sin GPU**, solo en CPU y con pesos aleatorios. Nunca se ejecutó:

- en ninguna **GPU CUDA** (ni inferencia fp16 real, ni `verificar_cuda.py` con éxito, ni el manejo de OOM real);
- en una **RTX 5060**, ni en **Windows**, ni con la instalación desde el índice `cu128`;
- con los **pesos reales**;
- con un celular, cámara o WiFi reales.

No hay cifras de rendimiento en GPU: mídelas con `verificar_cuda.py`.
