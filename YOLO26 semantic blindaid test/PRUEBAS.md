# Plan de pruebas (para el equipo)

Fecha: ______  Persona: ______  PC: ______  Celular: ______  Modo de blind_aid: ______

> **Seguridad:** nadie cruza ni se acerca al andén guiándose por la pantalla. Para el andén, grabar desde una zona
> segura y siempre con acompañante. Respetar las normas de grabación del lugar y la privacidad de las personas.

## 1. Entorno

- [ ] Instalación según `LEEME.md` sin errores
- [ ] torch sigue siendo `+cu128` tras instalar todo
- [ ] `python verificar_entorno.py` termina sin fallo (`echo $LASTEXITCODE` = 0)

Anotar: torch ______ | semántica media/p95 ______ ms | blind_aid media/p95 ______ ms

## 2. pytest

- [ ] `python -m pytest -q`: ____ pasan, ____ fallan, ____ omitidas
- [ ] `$env:PROBAR_MODELOS="1"; python -m pytest -q tests/test_modelos_reales.py`

## 3. Foto y video

- [ ] `python probar_archivo.py --entrada fotos\`
- [ ] `python probar_archivo.py --entrada video.mp4 --cada 15`
- [ ] Se generan imágenes anotadas, `detecciones.csv`, `semantica.csv`, `resumen.txt`
- [ ] Una ruta con tildes o caracteres chinos funciona

## 4. Webcam del PC (`https://localhost:8444`)

- [ ] Carga, pide permiso y muestra «cámara» y «resultado»
- [ ] El selector lista las cámaras; conectar y desconectar una USB lo actualiza
- [ ] El espejo se ve solo en «cámara»; el texto de «resultado» se lee bien
- [ ] Capas, opacidad, confianza, imgsz y calidad hacen efecto
- [ ] Si se usa modo api: aparece la franja roja «Cada imagen se envía a Roboflow»

## 5. Celular

- [ ] Carga por la IP y acepta el certificado (Android / iOS)
- [ ] Cámara trasera y frontal
- [ ] Rotar el celular no rompe la imagen
- [ ] La pantalla no se apaga; al volver de otra app sigue funcionando
- [ ] Apagar y encender el servidor: la página se reconecta
- [ ] `python cliente_simulado.py --ca certs/servidor.crt` (anotar FPS y p95)

## 6. Escenas

Anotar en cada una: aciertos, falsos positivos (detecta algo que no está), omisiones (no detecta algo que sí
está), FPS y p95.

| Escena | imgsz / conf | Aciertos | Falsos positivos | Omisiones | FPS | p95 ms | Notas |
|---|---|---|---|---|---|---|---|
| Acera | | | | | | | |
| Soportal con motos | | | | | | | |
| Cruce (desde la acera) | | | | | | | |
| Bordillo | | | | | | | |
| Escaleras (subida y bajada) | | | | | | | |
| Pavimento táctil | | | | | | | |
| Ascensor | | | | | | | |
| Escalera mecánica | | | | | | | |
| Andén (zona segura, con acompañante) | | | | | | | |
| De noche / lluvia (opcional) | | | | | | | |

## Conclusiones

- ¿`sidewalk` funciona en las aceras locales? ______
- Clases de blind_aid que sí sirven: ______
- Clases que habría que reentrenar: ______
