#!/usr/bin/env python3
"""Profundidad monocular en vivo con Depth Anything V2 (CPU).

Muestra en una sola ventana: imagen en vivo | mapa de profundidad coloreado.
Teclas: q o ESC para salir.
"""
import argparse
import os
import sys
import time

MODELO_DEF = "depth-anything/Depth-Anything-V2-Small-hf"
COLORMAPS = ("inferno", "turbo", "magma", "jet")
MEAN_DEF = [0.485, 0.456, 0.406]
STD_DEF = [0.229, 0.224, 0.225]
NOMBRE_VENTANA = "Depth Anything V2 - en vivo | profundidad (q/ESC para salir)"


def error(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def parsear_args():
    p = argparse.ArgumentParser(description="Profundidad en vivo con Depth Anything V2 (CPU).")
    p.add_argument("--camara", type=int, default=0, help="índice de la cámara (def. 0)")
    p.add_argument("--video", type=str, default=None, help="ruta de un archivo de video en lugar de la cámara")
    p.add_argument("--resolucion", type=str, default="1280x720",
                   help="resolución a pedir a la cámara, ANCHOxALTO (def. 1280x720; la cámara puede dar otra)")
    p.add_argument("--ancho-ventana", type=int, default=1600,
                   help="ancho inicial máximo de la ventana en píxeles; se respeta la proporción (def. 1600)")
    p.add_argument("--sin-bucle", action="store_true", help="con --video, terminar al final en vez de repetir")
    p.add_argument("--input-size", type=int, default=252, help="lado corto de entrada al modelo, múltiplo de 14 (def. 252)")
    p.add_argument("--target-fps", type=float, default=5.0, help="máximo de inferencias por segundo (def. 5)")
    p.add_argument("--hilos", type=int, default=os.cpu_count() or 1, help="hilos de CPU para torch (def. núcleos)")
    p.add_argument("--modelo", type=str, default=MODELO_DEF, help="id de Hugging Face o ruta local del modelo")
    p.add_argument("--colormap", choices=COLORMAPS, default="inferno", help="mapa de color (def. inferno)")
    p.add_argument("--ema", type=float, default=0.1, help="alpha de suavizado temporal de la normalización (def. 0.1)")
    p.add_argument("--pesos-aleatorios", action="store_true", help="usar pesos aleatorios (solo pruebas sin internet)")
    p.add_argument("--sin-ventana", action="store_true", help="no abrir ventana (pruebas headless)")
    p.add_argument("--max-frames", type=int, default=0, help="terminar tras N frames mostrados (0 = sin límite)")
    p.add_argument("--guardar", type=str, default=None, help="ruta .mp4 donde guardar el resultado")
    a = p.parse_args()
    if a.input_size < 14 or a.input_size % 14 != 0:
        sugerido = max(14, round(a.input_size / 14) * 14)
        error(f"--input-size debe ser un múltiplo de 14 (recibido {a.input_size}). Prueba con {sugerido}.")
    if a.target_fps <= 0:
        error("--target-fps debe ser mayor que 0.")
    if not 0 < a.ema <= 1:
        error("--ema debe estar en el rango (0, 1].")
    if a.hilos < 1:
        error("--hilos debe ser al menos 1.")
    try:
        a.res_ancho, a.res_alto = (int(v) for v in a.resolucion.lower().split("x"))
        assert a.res_ancho > 0 and a.res_alto > 0
    except Exception:
        error(f"--resolucion debe tener el formato ANCHOxALTO, por ejemplo 1280x720 (recibido '{a.resolucion}').")
    if a.video and not os.path.isfile(a.video):
        error(f"el video '{a.video}' no existe.")
    return a


def importar_dependencias():
    """Importa las dependencias pesadas con un mensaje claro si faltan."""
    try:
        global cv2, np, torch
        import cv2
        import numpy as np
        import torch
        import transformers  # noqa: F401
    except ImportError as e:
        error(f"falta una dependencia ({e.name or e}). Ejecuta: pip install -r requirements.txt")


def cargar_modelo(args):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DepthAnythingConfig
    mean, std = MEAN_DEF, STD_DEF
    if args.pesos_aleatorios:
        cfg = DepthAnythingConfig()
        cfg.backbone_config.out_indices = [3, 6, 9, 12]
        cfg.backbone_config.out_features = ["stage3", "stage6", "stage9", "stage12"]
        model = AutoModelForDepthEstimation.from_config(cfg)
    else:
        try:
            model = AutoModelForDepthEstimation.from_pretrained(args.modelo)
        except Exception as e:  # noqa: BLE001
            error(
                f"no se pudieron descargar/cargar los pesos de '{args.modelo}'.\n"
                f"  Detalle: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}\n"
                "  Sugerencias: revisa tu conexión a internet, usa una ruta local con --modelo, "
                "o usa --pesos-aleatorios solo para probar."
            )
        try:
            proc = AutoImageProcessor.from_pretrained(args.modelo)
            mean, std = list(proc.image_mean), list(proc.image_std)
        except Exception:  # noqa: BLE001
            pass  # se usan los valores ImageNet por defecto
    model.eval()
    return model, np.array(mean, np.float32), np.array(std, np.float32)


def preprocesar(frame_bgr, size, mean, std):
    h, w = frame_bgr.shape[:2]
    s = size / min(h, w)
    nh = max(14, int(round(h * s / 14)) * 14)
    nw = max(14, int(round(w * s / 14)) * 14)
    x = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (nw, nh), interpolation=cv2.INTER_CUBIC)
    x = (x.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous()


def inferir(model, x):
    with torch.inference_mode():
        return model(pixel_values=x).predicted_depth


def texto(img, s, org, color=(255, 255, 255), escala=0.55):
    """Texto con fondo oscuro para que sea legible."""
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(s, fuente, escala, 1)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base), (0, 0, 0), -1)
    cv2.putText(img, s, (x, y), fuente, escala, color, 1, cv2.LINE_AA)


def abrir_fuente(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            error(f"no se pudo abrir el video '{args.video}' (¿formato/códec no soportado?).")
        return cap
    cap = None
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(args.camara, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(args.camara)
    if cap.isOpened():
        # Muchas cámaras en Windows arrancan en 640x480 (4:3) aunque el sensor sea 16:9.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.res_ancho)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.res_alto)
    ok = cap.isOpened()
    if ok:
        ok, _ = cap.read()
    if not ok:
        cap.release()
        error(
            f"no se pudo abrir la cámara {args.camara}.\n"
            "  Sugerencias: prueba otro índice con --camara 1, cierra otras aplicaciones que usen la cámara "
            "(Teams, Zoom, navegador), y en Windows revisa Configuración > Privacidad > Cámara "
            "(permitir el acceso a aplicaciones de escritorio)."
        )
    return cap


def crear_ventana(alto, ancho, ancho_max):
    """Ventana redimensionable con tamaño inicial proporcional a la imagen (sin deformarla)."""
    flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(NOMBRE_VENTANA, flags)
    escala = min(1.0, ancho_max / ancho)
    cv2.resizeWindow(NOMBRE_VENTANA, max(1, int(ancho * escala)), max(1, int(alto * escala)))


def main():
    args = parsear_args()
    importar_dependencias()
    torch.set_num_threads(args.hilos)
    cmap = getattr(cv2, f"COLORMAP_{args.colormap.upper()}")

    cap = abrir_fuente(args)  # primero la fuente: falla rápido si no hay cámara
    print(f"Cargando modelo ({'PESOS ALEATORIOS' if args.pesos_aleatorios else args.modelo}) ...")
    try:
        model, mean, std = cargar_modelo(args)
    except SystemExit:
        cap.release()
        raise
    print("Calentando el modelo ...")
    inferir(model, preprocesar(np.zeros((480, 640, 3), np.uint8), args.input_size, mean, std))

    es_video = bool(args.video)
    fps_nativo = cap.get(cv2.CAP_PROP_FPS) if es_video else 0
    if not fps_nativo or fps_nativo != fps_nativo or fps_nativo < 1:
        fps_nativo = 30.0
    periodo_video = 1.0 / fps_nativo
    intervalo = 1.0 / args.target_fps

    writer = None
    lo = hi = None
    mapa_color = None
    ultima_inf = -1e9
    n_frames = n_inf = 0
    lat_total = 0.0
    lat_inf = lat_pp = 0.0
    fps_vis = fps_inf = 0.0
    t_prev_frame = None
    t_prev_inf = None
    t_inicio = time.perf_counter()
    ventana_creada = False

    try:
        while True:
            t_frame = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if es_video and not args.sin_bucle and n_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    if not es_video:
                        print("Aviso: la cámara dejó de entregar frames.", file=sys.stderr)
                    break
            h, w = frame.shape[:2]
            if n_frames == 0:
                print(f"Resolución de la fuente: {w}x{h} (ventana: {2 * w}x{h} antes de escalar)")

            ahora = time.perf_counter()
            if mapa_color is None or ahora - ultima_inf >= intervalo:
                t0 = time.perf_counter()
                x = preprocesar(frame, args.input_size, mean, std)
                t1 = time.perf_counter()
                d = inferir(model, x)
                t2 = time.perf_counter()
                d = torch.nn.functional.interpolate(d.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)
                d = d[0, 0].float().numpy()
                nlo, nhi = np.percentile(d, [2, 98])
                if lo is None:
                    lo, hi = float(nlo), float(nhi)
                else:
                    lo = (1 - args.ema) * lo + args.ema * float(nlo)
                    hi = (1 - args.ema) * hi + args.ema * float(nhi)
                norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
                mapa_color = cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)
                t3 = time.perf_counter()
                lat_inf = (t2 - t1) * 1000
                lat_pp = ((t1 - t0) + (t3 - t2)) * 1000
                lat_total += lat_inf + lat_pp
                n_inf += 1
                ultima_inf = t3
                if t_prev_inf is not None:
                    inst = 1.0 / max(t3 - t_prev_inf, 1e-6)
                    fps_inf = inst if fps_inf == 0 else 0.7 * fps_inf + 0.3 * inst
                t_prev_inf = t3

            salida = np.hstack([frame, mapa_color])
            texto(salida, f"FPS vista: {fps_vis:.1f}", (8, 22))
            texto(salida, f"FPS inferencia: {fps_inf:.1f} (objetivo {args.target_fps:g})", (8, 46))
            texto(salida, f"Latencia: {lat_inf:.0f} ms (+{lat_pp:.0f} ms pre/post)", (8, 70))
            texto(salida, f"input-size: {args.input_size}  hilos: {args.hilos}", (8, 94))
            if args.pesos_aleatorios:
                texto(salida, "PESOS ALEATORIOS", (8, 118), color=(0, 0, 255))

            if args.guardar and writer is None:
                fps_w = fps_nativo if es_video else 20.0
                writer = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*"mp4v"), fps_w, (salida.shape[1], salida.shape[0]))
                if not writer.isOpened():
                    error(f"no se pudo crear el archivo de salida '{args.guardar}'.")
            if writer is not None:
                writer.write(salida)

            n_frames += 1
            if t_prev_frame is not None:
                inst = 1.0 / max(t_frame - t_prev_frame, 1e-6)
                fps_vis = inst if fps_vis == 0 else 0.9 * fps_vis + 0.1 * inst
            t_prev_frame = t_frame

            espera_ms = 1
            if es_video:  # respetar el FPS nativo del archivo
                resto = periodo_video - (time.perf_counter() - t_frame)
                if resto > 0:
                    if args.sin_ventana:
                        time.sleep(resto)
                    else:
                        espera_ms = max(1, int(resto * 1000))
            if not args.sin_ventana:
                if not ventana_creada:
                    crear_ventana(salida.shape[0], salida.shape[1], args.ancho_ventana)
                    ventana_creada = True
                cv2.imshow(NOMBRE_VENTANA, salida)
                k = cv2.waitKey(espera_ms) & 0xFF
                if k in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.max_frames and n_frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.sin_ventana:
            cv2.destroyAllWindows()

    dur = time.perf_counter() - t_inicio
    print("\n--- Resumen ---")
    print(f"Frames mostrados : {n_frames}")
    print(f"Inferencias      : {n_inf}")
    print(f"Latencia media   : {lat_total / n_inf:.1f} ms (inferencia + pre/post)" if n_inf else "Latencia media   : n/d")
    print(f"FPS medio        : {n_frames / dur:.1f} (visualización), {n_inf / dur:.2f} (inferencia)" if dur > 0 else "")
    if args.guardar:
        print(f"Video guardado en: {args.guardar}")
    cap.release()


if __name__ == "__main__":
    main()

