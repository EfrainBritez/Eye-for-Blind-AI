# Profundidad en vivo desde el celular (WiFi) con Depth Anything V2

El celular captura la cámara desde el navegador, envía los frames por WiFi a tu PC con Windows, la PC calcula
el mapa de profundidad (CPU) y lo devuelve al celular, que muestra **imagen enviada | profundidad** con métricas
de latencia. No hay que instalar nada en el celular.

## Arquitectura

```
 Celular (navegador)                         PC con Windows (servidor.py)
 +----------------------+   wss (WiFi)    +--------------------------------------+
 | getUserMedia (HTTPS) |  JPEG + id/t    | aiohttp: /, /static, /ws, /salud,    |
 | canvas -> JPEG       | --------------> |          /certificado.crt            |
 | 1 frame en vuelo     |                 |  ranura "pendiente" por conexión     |
 | muestra enviada+prof | <-------------- |  despachador round-robin             |
 | métricas (E2E, FPS)  |  JPEG profund.  |  -> 1 hilo: decodif.+modelo+colormap |
 +----------------------+  + tiempos JSON +--------------------------------------+
```

- HTTPS con certificado autofirmado generado automáticamente: el navegador **solo permite la cámara en páginas HTTPS**.
- Contrapresión: la página mantiene un único frame en vuelo. El servidor guarda un frame pendiente por conexión
  (el nuevo reemplaza al viejo y avisa con `descartado`) y hace **una sola inferencia a la vez** repartiendo por turnos
  entre los clientes.

## Requisitos

- Windows con Python 3.10 o superior, PC y celular en la **misma red WiFi**.
- Unos 100 MB libres para los pesos del modelo (se descargan la primera vez) y conexión a internet en ese momento.

## Instalación (PowerShell)

Desde la carpeta `wireless` (por ejemplo `C:\Claude\Projects\Deep Anything Test\wireless`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-wireless.txt
```

Si PowerShell bloquea el script de activación, usa `.\.venv\Scripts\activate.bat` desde `cmd`, o ejecuta
`Set-ExecutionPolicy -Scope Process Bypass` antes.

## Arrancar el servidor

Primero con los **pesos reales** (la primera vez descarga ~100 MB de Hugging Face):

```powershell
python servidor.py
```

El servidor imprime las URLs, por ejemplo:

```
Abre en el celular (misma red WiFi) una de estas direcciones:
  >>> https://192.168.1.34:8443    <-- la más probable (WiFi)
      https://172.22.48.1:8443    (dudosa: suele ser vEthernet/WSL/Hyper-V)
```

Si arranca con `--pesos-aleatorios`, imprime una advertencia y la página muestra un aviso rojo: el resultado no
tiene sentido (solo sirve para probar conexión y tiempos). `Ctrl+C` cierra el servidor y muestra un resumen.

### Cómo averiguar la IP

Lo imprime el servidor (la más probable va marcada). Para comprobarlo a mano: `ipconfig` y busca el adaptador
**«Adaptador de LAN inalámbrica Wi-Fi»** → «Dirección IPv4». Ignora las de adaptadores `vEthernet`, WSL o Hyper-V
(suelen empezar por 172.16-31). Si el servidor se equivoca, fuerza la IP con `--ip 192.168.1.34`.

## Abrir la página en el celular

1. Abre en el navegador del celular la URL marcada, por ejemplo `https://192.168.1.34:8443`.
2. Aparecerá un aviso de certificado (es autofirmado, normal):
   - **Chrome Android**: «Configuración avanzada» → «Acceder a 192.168.x.x (sitio no seguro)».
   - **Safari iOS**: «Mostrar detalles» → «visitar este sitio web» → confirmar.
   - **Plan B (iOS, si Safari no deja continuar o la cámara falla)**: abre `https://IP:8443/certificado.crt`, descarga el
     perfil, instálalo en *Ajustes → General → VPN y gestión de dispositivos*, y actívalo en
     *Ajustes → General → Información → Ajustes de confianza de certificados*.
3. Pulsa **Iniciar** y permite el acceso a la cámara.

El certificado se guarda en `certs/` y se regenera solo si cambia tu IP o va a vencer (397 días). Si cambias de
red, recarga el servidor y vuelve a aceptar el aviso.

## Firewall de Windows

La primera vez, Windows Defender muestra un diálogo: marca **Redes privadas** y pulsa «Permitir acceso».
Si tu WiFi está catalogada como **Pública**, cámbiala a **Privada** (Configuración → Red e Internet → Wi-Fi →
propiedades) o crea la regla (PowerShell como administrador):

```powershell
netsh advfirewall firewall add rule name="DepthAnything 8443" dir=in action=allow protocol=TCP localport=8443 profile=private
```

## Parámetros

Servidor (`python servidor.py ...`):

| Parámetro | Defecto | Notas |
|---|---|---|
| `--host` | 0.0.0.0 | interfaz de escucha |
| `--puerto` | 8443 | |
| `--input-size` | 252 | múltiplo de 14; **recomendado 252** (196 si va lento). También se cambia desde la página |
| `--hilos` | núcleos | hilos de CPU de torch |
| `--modelo` | Depth-Anything-V2-Small-hf | id de Hugging Face o ruta local |
| `--pesos-aleatorios` | no | solo pruebas sin internet |
| `--colormap` | inferno | inferno, turbo, magma, jet (cambia en caliente) |
| `--ema` | 0.1 | suavizado de la normalización (en caliente) |
| `--calidad-jpeg` | 80 | del mapa devuelto (en caliente) |
| `--max-clientes` | 4 | |
| `--ip` | auto | fuerza la IP del certificado y de las URLs |
| `--dir-cert` | `certs/` | |

Página (controles en el celular): FPS objetivo (1-15; **recomendado 5**), resolución de captura 480p/720p/1080p,
resolución de envío (lado largo 320/480/**640**/960), calidad JPEG de subida, cámara frontal/trasera, pausa,
«Original en vivo» (muestra el video en directo en vez de la imagen enviada) y, afectando a todos los clientes,
colormap, EMA e input-size.

Recomendación de partida: `--input-size 252`, 5 FPS, envío 640. Si va lento, baja input-size a 196, o el envío a 480.

## Cómo leer las métricas

- **FPS**: imágenes de profundidad mostradas por segundo.
- **E2E ms**: desde que el celular captura el frame hasta que se muestra la profundidad; se ven la última, p50 y p95 de las últimas 100.
- **Desglose** (media de las últimas 20): *codif. cel.* (dibujar + JPEG en el celular), *red+WS* (ida y vuelta menos lo que tardó el servidor),
  *cola* (espera en el servidor antes de inferir), *decod./pre/inferencia/post/cod. JPEG* (tiempos del servidor), *render* (decodificar y mostrar).
  Casi siempre domina la *inferencia*; si domina *red+WS*, hay problema de WiFi; si domina *cola*, hay varios clientes compitiendo.
- **Subida/Bajada**: KB/s y total en KB. **Descartados**: frames que el servidor reemplazó por uno más nuevo. **Perdidos**: sin respuesta en 5 s.
- Los relojes del celular y la PC no se comparan: el servidor solo aporta duraciones.

## Cliente simulado y pruebas (sin celular)

Con el servidor en marcha y un `sample_video.mp4` en la carpeta padre (o dentro de `wireless`, o con `--video`):

```powershell
python cliente_simulado.py --ca certs/servidor.crt --duracion 20 --clientes 1
python cliente_simulado.py --ca certs/servidor.crt --duracion 20 --clientes 2 --input-size 196
```

Verifica el certificado con `--ca` (usa `--inseguro` para omitirlo). Si no encuentra el video, lo dice y muestra dónde buscó.
Opciones: `--url`, `--fps`, `--ancho`, `--calidad`, `--guardar-dir`.

Pruebas automáticas (usan pesos aleatorios, no necesitan internet):

```powershell
python -m pytest -q
```

La prueba `test_pagina.py` abre la página en un Chrome real y solo se ejecuta si tienes Playwright
(`pip install playwright`; usa Chrome instalado o `python -m playwright install chromium`); si no, se omite.
La de equivalencia con `depth_camara_vivo.py` se omite si ese archivo no está en la carpeta padre.

## Solución de problemas

- **No carga en el celular**: comprueba que ambos están en la misma WiFi (no datos móviles, no otra red); prueba otra de las IP
  impresas (la de `vEthernet`/WSL/Hyper-V, 172.16-31.*, no es la WiFi); revisa el firewall (sección anterior); desactiva
  VPN en la PC y el celular; si la red es de invitados o el router tiene «aislamiento de AP/cliente», los dispositivos no se ven entre sí:
  usa la red principal o un hotspot del celular/PC. Prueba desde el navegador de la propia PC: `https://127.0.0.1:8443`.
- **«hace falta HTTPS» / no hay cámara**: abriste `http://`; usa la URL `https://` y acepta el certificado.
- **Permiso de cámara denegado**: toca el candado de la barra de direcciones → Permisos → Cámara → Permitir, y recarga.
- **Pantalla negra**: otra app usa la cámara, o aún no pulsaste Iniciar; prueba la otra cámara o menor resolución de captura.
  En iOS, comprueba que Safari tiene permiso para la cámara (Ajustes → Safari → Cámara).
- **Muy lento** (E2E de varios cientos de ms o FPS bajos): es el cálculo en CPU. Baja `input-size` (196/168), reduce los FPS,
  usa un solo cliente, cierra otros programas pesados. Mira el desglose: si *red+WS* es alto, acércate al router.
- **Se desconecta**: la página reconecta sola; mantén la pantalla encendida y la pestaña en primer plano (al ocultarla, se pausa).
- **Puerto ocupado**: usa `--puerto 8444` (y abre ese puerto en el firewall).

## Qué no se probó

Todo se desarrolló y probó en un contenedor Linux, sin celular, sin cámara y sin Hugging Face. No se probó:

- Un **celular real** (Chrome Android / Safari iOS), ni la instalación del perfil de certificado en iOS.
- **WiFi real**: todas las medidas son contra `localhost`, así que la latencia de red real (y el aislamiento de AP) no están medidos.
- **Pesos reales**: solo pesos aleatorios (la inferencia cuesta lo mismo, pero el mapa no tiene sentido y no se pudo juzgar su calidad).
- **Windows real**: no se ejecutó en Windows (rutas con `pathlib`, `Ctrl+C` y diálogo de firewall no verificados allí). Sí se verificó `Ctrl+C` en Linux.
- La página sí se probó con Chrome de escritorio (Playwright, cámara simulada) y con el cliente simulado.

Medidas hechas aquí (CPU de 4 núcleos del contenedor, pesos aleatorios, localhost, video de muestra a 640 px de lado largo, 5 FPS objetivo, 20 s):

| input-size | Clientes | FPS total | E2E p50 / p95 (ms) | Inferencia (ms) | Cola (ms) |
|---|---|---|---|---|---|
| 252 | 1 | 3.4 | 290 / 345 | 273 | 0 |
| 252 | 2 | 3.2 (1.6 c/u) | 609-630 / 810-847 | 297-305 | 304-306 |
| 196 | 1 | 4.0 | 247 / 331 | 231 | 0 |
| 196 | 2 | 4.4 (2.2 c/u) | 437-439 / 556-558 | 216 | 216-222 |

Con un cliente, la red local (localhost) y la codificación sumaron menos de ~15 ms; en tu PC la inferencia y la WiFi darán otras cifras.
Con dos clientes la inferencia se reparte por turnos y la cola se iguala a una inferencia.
