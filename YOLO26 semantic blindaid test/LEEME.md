# Calle en vivo: YOLO26 semántico + blind_aid (celular o webcam)

Prueba de concepto para detectar objetos en calle, aceras y MRT. El navegador (celular o webcam del PC) envía
frames por HTTPS a tu PC con Windows, que ejecuta dos modelos y devuelve la imagen anotada más los datos:

- **YOLO26 semántico** (`yolo26n-sem.pt`, Cityscapes, 19 clases): pinta calzada, acera, personas, motos, etc.
- **blind_aid_yolov8n** (Roboflow, 28 clases): cajas de bordillos, escaleras, pavimento táctil, ascensor,
  escalera mecánica, etc.

Cajas: amarillo = pavimento táctil, rojo = desniveles, celeste = MRT, verde = resto.

> **No usar para cruzar calles ni acercarse al andén.**

Siguiente paso posible (no incluido): añadir Depth Anything para estimar distancias.

**Nada de esta carpeta se ha ejecutado todavía** (ver «Qué no se probó»). El plan de pruebas está en `PRUEBAS.md`.

## Instalación (PowerShell, Python 3.14)

El índice `cu128` de PyTorch lista ruedas de Windows para Python 3.12, 3.13 y 3.14 (hasta torch 2.11.0). Si algún otro
paquete falla con 3.14, crea el entorno con Python 3.12.

Necesitas Windows, Python 3.14, el driver NVIDIA actualizado (`nvidia-smi` debe mostrar la GPU) e internet.
Desde esta carpeta (el nombre lleva espacios: usa comillas, p. ej. `cd "YOLO26 semantic blindaid test"`):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 1) torch con CUDA 12.8, SIEMPRE primero
pip install "torch>=2.9,<2.16" torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) el resto
pip install -r requirements.txt
# 3) opcional: solo para --blindaid roboflow
pip install -r requirements-roboflow.txt
# 4) comprobar que torch sigue siendo +cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Debe imprimir algo como `2.11.0+cu128 True`. Si salió `+cpu`, mira «Problemas típicos».
Si PowerShell bloquea la activación: `Set-ExecutionPolicy -Scope Process Bypass`.

## Clave de Roboflow

Entra en https://app.roboflow.com/settings/api, copia tu clave privada y defínela en la misma ventana de
PowerShell (se pierde al cerrarla):

```powershell
$env:ROBOFLOW_API_KEY="..."
```

La clave se lee solo de esa variable. No la escribas en archivos ni en capturas de pantalla.

## Tres formas de cargar blind_aid (`--blindaid`)

| Modo | Qué necesita | ¿Las imágenes salen del PC? | Notas |
|---|---|---|---|
| `roboflow` | clave + `requirements-roboflow.txt` | No | Descarga la primera vez a `pesos/roboflow`. En Windows exige el «Modo de desarrollador». Puede correr en CPU |
| `archivo` | un `.pt`/`.onnx` propio en `pesos/blind_aid.pt` (o `--pesos-blindaid`) | No | P. ej. reentrenado con el dataset |
| `api` | clave | **Sí, a Roboflow** | Gasta créditos. Una llamada cada `--api-cada-ms`, máximo `--api-max` |

`auto` (por defecto) usa `archivo` si el fichero existe y, si no, `roboflow` si hay clave. **Nunca elige `api`.**
`--blindaid no` deja solo la semántica. La página de Roboflow no ofrece descargar el `.pt` de este modelo.
Un `.onnx` propio necesita `onnxruntime` (ultralytics puede intentar instalarlo solo).

En modo `api`, entre llamadas se muestran las últimas detecciones (la página indica su antigüedad): las cajas
van retrasadas respecto a la imagen. Además, cada llamada detiene el video mientras responde Roboflow.

## Arrancar

```powershell
python verificar_entorno.py
python servidor.py
```

La primera vez se descarga `pesos/yolo26n-sem.pt`. Si no puede usar la GPU, **termina con un error**; nunca pasa a
CPU sin avisar.

### Webcam del propio PC

Abre `https://localhost:8444`, acepta el aviso del certificado, pulsa **Iniciar** y permite la cámara. Después de
conceder el permiso, el selector «Cámara» muestra también las cámaras reales (USB, virtual, etc.).

### Celular, certificado y firewall

1. PC y celular en la **misma red WiFi**. Abre en el celular la URL marcada con `>>>` (si no es, mira `ipconfig` y
   usa `--ip`).
2. Acepta el aviso del certificado autofirmado. Chrome Android: «Configuración avanzada» → «Acceder a …».
   Safari iOS: «Mostrar detalles» → «visitar este sitio web». Si iOS no deja usar la cámara, abre
   `https://IP:8444/certificado.crt`, instala el perfil (Ajustes → General → VPN y gestión de dispositivos) y
   actívalo en Ajustes → General → Información → Ajustes de confianza de certificados.
3. Firewall de Windows: permite el acceso en **redes privadas**, o (PowerShell como administrador):

```powershell
netsh advfirewall firewall add rule name="YOLO26 blindaid 8444" dir=in action=allow protocol=TCP localport=8444 profile=private
```

Para pruebas en la calle, el celular y el PC deben seguir en la misma red (p. ej. el punto de acceso del celular).

## Probar con archivos y sin cámara

```powershell
python probar_archivo.py --entrada fotos\ --salida resultados
python probar_archivo.py --entrada calle.mp4 --cada 15 --max-frames 100
# con el servidor en marcha, en otra ventana:
python cliente_simulado.py --ca certs/servidor.crt --duracion 20
python -m pytest -q
```

`probar_archivo.py` guarda imágenes anotadas, `detecciones.csv`, `semantica.csv` y `resumen.txt`. Las pruebas de
`pytest` usan modelos falsos; las reales se activan con `$env:PROBAR_MODELOS="1"`.

## Parámetros

| Parámetro | Defecto | Notas |
|---|---|---|
| `--dispositivo` | cuda | `cuda`, `cpu` o `auto` |
| `--sin-fp16` | no | fp32 en la GPU |
| `--pesos-semantico` | `pesos/yolo26n-sem.pt` | se descarga si falta |
| `--blindaid` | auto | `auto`, `roboflow`, `archivo`, `api`, `no` |
| `--pesos-blindaid` | `pesos/blind_aid.pt` | modo `archivo` |
| `--blindaid-id` | `blind_aid_yolov8n-o7fs2/7` | modos `roboflow` y `api` |
| `--api-cada-ms` / `--api-max` | 1000 / 200 | modo `api` |
| `--conf` | 0.4 | confianza de blind_aid (0.05 a 0.95) |
| `--alfa` | 0.45 | opacidad de la semántica |
| `--imgsz` | 1024 | 512, 640, 768 o 1024 (solo semántica) |
| `--calidad-jpeg` | 80 | del resultado |
| `--max-clientes` | 4 | una sola inferencia a la vez |
| `--puerto` / `--host` | 8444 / 0.0.0.0 | |
| `--ip`, `--dir-cert` | auto, `certs/` | |

Capas, opacidad, confianza, imgsz y calidad se cambian también desde la página.
`https://IP:8444/salud` devuelve el estado (dispositivo, modo, VRAM).

## Problemas típicos

- **torch `+cpu` o «CUDA de compilación: ninguna»**: `pip uninstall -y torch torchvision` y reinstala desde `cu128`.
- **`no kernel image is available`**: torch demasiado antiguo para la serie RTX 50. Reinstala desde `cu128`.
- **WinError 1314 en modo `roboflow`**: Configuración → Sistema → Para desarrolladores → **Modo de desarrollador**.
- **«no hay forma de cargar blind_aid»**: define la clave, pon un archivo de pesos, o usa `--blindaid no`.
- **HTTP 401/403/429 en modo `api`**: clave incorrecta, sin permiso, o sin créditos / demasiadas peticiones.
- **Sin memoria en la GPU**: baja `imgsz` y cierra otros programas que usen la GPU.
- **No carga en el celular**: misma WiFi (no invitados), firewall, VPN desactivada, IP correcta.

## Licencias

- **Ultralytics** (código y pesos YOLO26): **AGPL-3.0**. Revísala antes de distribuir o publicar un servicio.
- **blind_aid_yolov8n**: **CC BY 4.0** (hay que citar al autor del proyecto en Roboflow).

## Límites

- Cityscapes son ciudades **europeas**: `sidewalk` puede fallar en Taiwán (soportales, motos en la acera).
- blind_aid declara mAP@50 57.2 %, precisión 62.8 % y recall 53.9 %: **pierde cerca de la mitad de los objetos**.
- No estima distancias.

## Qué no se probó

**NADA se ha ejecutado**: ni las pruebas, ni el servidor, ni los modelos, ni la instalación de paquetes, ni la
página en un navegador. Solo se revisó la sintaxis. Tampoco hay cifras de rendimiento.
