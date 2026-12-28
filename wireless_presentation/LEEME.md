# Presentación: la cámara del celular y su profundidad en el monitor

El celular es la cámara (abre una página en el navegador y envía el video por WiFi). Tu PC calcula la profundidad
con Depth Anything V2 Small en la GPU NVIDIA y el **monitor muestra en vivo**, en `https://localhost:8443/visor`,
la cámara junto al mapa de profundidad. Carpeta autocontenida (parte de `wireless_cuda/`, que no hace falta).

## Instalación (PowerShell)

Necesitas Windows, Python 3.10 o superior, el driver NVIDIA actualizado (`nvidia-smi` debe mostrar la GPU) e internet.
Desde esta carpeta, con un venv propio:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-cuda.txt
python verificar_cuda.py
```

Primero torch con CUDA y después el resto. No hace falta el CUDA Toolkit. Si PowerShell bloquea la activación:
`Set-ExecutionPolicy -Scope Process Bypass`. La primera vez se descargan ~100 MB de pesos.

## Arrancar y ver en el monitor

1. `python servidor.py`. Debe imprimir `GPU: ...`; si no puede usar la GPU termina con un error (para probar en CPU:
   `--dispositivo cpu`).
2. Se abre solo el navegador de la PC en `https://localhost:8443/visor`. Si no, ábrelo a mano.
3. La PC avisa del certificado autofirmado: «Configuración avanzada» → «Acceder a localhost» (una vez por navegador).
4. Verás «Esperando la cámara del celular» con la dirección que hay que abrir en el celular.
5. En el celular abre esa dirección, acepta el certificado, pulsa **Iniciar** y permite la cámara.
6. En el monitor aparecen la cámara y la profundidad. **F** o el botón: pantalla completa (Esc para salir).

Los ajustes (colormap, suavizado, `input-size`) se cambian desde el celular; la leyenda «lejos/cerca» sigue al
colormap. La imagen del monitor no se refleja, aunque uses la cámara frontal. Con varios celulares el monitor sigue a
uno solo y pasa a otro si ese se desconecta o deja de enviar más de 2 s. Si no llegan imágenes durante más de 3 s,
el visor vuelve a la pantalla de espera.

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

## Parámetros

| Parámetro | Defecto | Notas |
|---|---|---|
| `--visor-en-red` | no | permite abrir `/visor` desde otros equipos. **Cualquiera en la red podrá ver la cámara** |
| `--sin-abrir` | no | no abre el navegador de la PC |
| `--dispositivo` | cuda | `cuda`, `cpu` o `auto` (GPU y, si no se puede, CPU con aviso) |
| `--sin-fp16` | no | usa fp32 en la GPU |
| `--input-size` | 518 | múltiplo de 14; menor = más rápido y menos detalle. Se cambia desde el celular |
| `--hilos` | núcleos | hilos de CPU de torch (importa sobre todo con `--dispositivo cpu`) |
| `--puerto` / `--host` | 8443 / 0.0.0.0 | |
| `--modelo` | Depth-Anything-V2-Small-hf | id de Hugging Face o ruta local |
| `--pesos-aleatorios` | no | solo pruebas: el mapa no tiene sentido |
| `--colormap`, `--ema`, `--calidad-jpeg` | inferno, 0.1, 80 | se cambian desde el celular (calidad solo por parámetro) |
| `--max-clientes` | 4 | celulares a la vez; los visores no cuentan (máximo 4 visores) |
| `--ip`, `--dir-cert` | auto, `certs/` | |

`https://IP:8443/salud` devuelve dispositivo, clientes, visores y VRAM usada.

## Problemas típicos

- **El visor se queda en «Esperando la cámara»**: en el celular no se pulsó Iniciar, la página quedó en segundo plano
  o la pantalla apagada (deja de enviar), o el celular no llega a la PC (ver siguiente punto).
- **No carga en el celular**: misma WiFi (no invitados ni datos móviles), firewall, VPN desactivada, IP correcta.
- **«No se pudo abrir el puerto 8443»**: `wireless/`, `wireless_cuda/` y esta carpeta usan el mismo puerto. Cierra el
  otro servidor o usa `--puerto`.
- **403 al abrir `/visor`**: se abrió desde otro equipo. Ábrelo en la PC del servidor o usa `--visor-en-red`.
- **«CUDA de compilación: ninguna» / versión `+cpu`**: `pip uninstall -y torch torchvision` y reinstala desde `cu128`.
- **`no kernel image is available` o `sm_120` no compatible**: torch demasiado antiguo para la serie RTX 50.
- **`is_available()` es False con torch `+cu128`**: actualiza el driver y revisa `nvidia-smi`.
- **Sin memoria en la GPU**: el celular muestra el error y el servidor sigue. Baja `input-size`.

## Sin celular y pruebas

Con el servidor en marcha, esto imita al celular con `..\sample_video.mp4` (o `--video RUTA`) y se ve en el visor:

```powershell
python cliente_simulado.py --ca certs/servidor.crt --duracion 20
python -m pytest -q
```

Las pruebas usan CPU y pesos aleatorios; la de GPU se omite sin CUDA. Las de las páginas necesitan Playwright
(`pip install playwright` y `playwright install chromium`, o la variable `CHROMIUM_PATH`); sin él se omiten.

## Qué no se probó

El desarrollo fue en un contenedor Linux **sin GPU**, solo en CPU y con pesos aleatorios. No se probó:

- en **Windows**, ni con ninguna **GPU CUDA**, ni con la instalación desde `cu128`;
- con los **pesos reales** (tampoco, por tanto, el aspecto del mapa ni la leyenda lejos/cerca con una escena real);
- con un **celular**, cámara o WiFi reales (el navegador se probó con una cámara falsa);
- la apertura automática del navegador ni la pantalla completa en un monitor real.

No hay cifras de rendimiento en GPU: mídelas con `verificar_cuda.py`.
