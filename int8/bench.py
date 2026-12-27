"""Benchmark de latencia FP32 vs INT8 (CPU) con el método del sweep del notebook.

Uso: python bench.py --isa native|avx2_vnni|avx2 --sizes 196 252 --rounds 5
El script se relanza en un subproceso con las variables de entorno del perfil ISA
(deben fijarse ANTES de importar torch/openvino).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
VARIANTES = ["torch_fp32", "torch_dyn_int8", "ort_fp32", "ort_dyn_int8", "ort_qdq_int8", "ov_fp32", "ov_int8"]
# ¿respeta la variante ONEDNN_MAX_CPU_ISA / el perfil ISA?
RESPETA = {
    "torch_fp32": "parcial",        # conv/oneDNN sí; GEMM vía MKL solo con MKL_ENABLE_INSTRUCTIONS
    "torch_dyn_int8": "no",         # FBGEMM/x86 detecta CPU por su cuenta
    "ort_fp32": "no", "ort_dyn_int8": "no", "ort_qdq_int8": "no",   # MLAS
    "ov_fp32": "si", "ov_int8": "si",                               # oneDNN interno del plugin CPU (verificado en meta)
}


def lanzar_padre(a):
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "4"
    if a.isa == "avx2_vnni":
        env["ONEDNN_MAX_CPU_ISA"] = "AVX2_VNNI"; env["MKL_ENABLE_INSTRUCTIONS"] = "AVX2"
    elif a.isa == "avx2":
        env["ONEDNN_MAX_CPU_ISA"] = "AVX2"; env["MKL_ENABLE_INSTRUCTIONS"] = "AVX2"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child"] + sys.argv[1:]
    sys.exit(subprocess.call(cmd, env=env))


def construir(variante, model, d, size, x0):
    """Devuelve una función numpy/torch -> tensor (1,H,W) o lanza excepción si no se puede."""
    import numpy as np, torch
    if variante == "torch_fp32":
        def f(x):
            with torch.inference_mode():
                return model(pixel_values=x).predicted_depth
        return f
    if variante == "torch_dyn_int8":
        import copy
        torch.backends.quantized.engine = "x86"
        qm = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8)
        def f(x):
            with torch.inference_mode():
                return qm(pixel_values=x).predicted_depth
        return f
    if variante.startswith("ort_"):
        import onnxruntime as ort
        arch = {"ort_fp32": "fp32.onnx", "ort_dyn_int8": "ort_dyn.onnx", "ort_qdq_int8": "ort_qdq.onnx"}[variante]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(str(d / arch), so, providers=["CPUExecutionProvider"])
        nombre = s.get_inputs()[0].name
        def f(x):
            return torch.from_numpy(s.run(None, {nombre: x.numpy()})[0])
        return f
    if variante.startswith("ov_"):
        import openvino as ov
        arch = "ov_fp32.xml" if variante == "ov_fp32" else "ov_int8.xml"
        cfg = {"INFERENCE_NUM_THREADS": 4, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
               "INFERENCE_PRECISION_HINT": "f32"}   # siempre f32: si no, Sapphire Rapids usaría BF16/AMX
        cm = ov.Core().compile_model(str(d / arch), "CPU", cfg)
        req = cm.create_infer_request()
        f = lambda x: torch.from_numpy(np.array(req.infer({0: x.numpy()})[0]))
        f.compiled = cm
        return f
    raise ValueError(variante)


def _v(x):
    return x.value if hasattr(x, "value") else x


def info_isa_ov(compiled):
    """Extrae primitiveType / precisión de ejecución del modelo en runtime de OpenVINO."""
    import collections
    prims = collections.Counter(); precs = collections.Counter()
    for op in compiled.get_runtime_model().get_ordered_ops():
        rt = op.get_rt_info()
        if "primitiveType" in rt:
            prims[str(_v(rt["primitiveType"]))] += 1
        if "runtimePrecision" in rt:
            precs[str(_v(rt["runtimePrecision"]))] += 1
    txt = " ".join(prims).lower()
    return {"primitive_types": dict(prims), "runtime_precisions": dict(precs),
            "contiene_amx": "amx" in txt, "contiene_avx512": "avx512" in txt,
            "contiene_avx2": "avx2" in txt}


def hijo(a):
    import numpy as np, pandas as pd
    import torch
    from dav2_common import frames_eval, load_model, postprocess, preprocess, set_threads
    set_threads(4)
    import importlib.metadata as im
    model = load_model(a.weights, seed=0)
    frames = frames_eval(8)
    meta = {"isa": a.isa, "weights": a.weights, "rounds": a.rounds, "sizes": a.sizes, "warmup": 3,
            "env": {k: os.environ.get(k) for k in ("ONEDNN_MAX_CPU_ISA", "MKL_ENABLE_INSTRUCTIONS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "versiones": {p: im.version(p) for p in ("torch", "onnx", "onnxruntime", "openvino", "nncf", "transformers", "numpy", "opencv-python-headless") if _tiene(p)},
            "ov_isa": {}, "variantes_fallidas": {}, "omitidas": []}
    try:
        meta["cpu_model"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
        fl = [l for l in open("/proc/cpuinfo") if l.startswith("flags")][0].split()
        meta["cpu_flags"] = [f for f in fl if f.startswith(("avx", "amx", "fma", "sse4")) or f in ("f16c",)]
    except Exception as e:
        meta["cpu_model"] = repr(e)
    filas = []
    for size in a.sizes:
        d = Path(a.models) / a.weights / str(size)
        x0 = preprocess(frames[0], size)
        fns, fallo = {}, {}
        for v in VARIANTES:
            try:
                fns[v] = construir(v, model, d, size, x0)
                for _ in range(3):  # calentamiento (pipeline completo)
                    _medir(fns[v], frames[0], size, postprocess, preprocess)
                if v.startswith("ov_"):
                    meta["ov_isa"].setdefault(f"{v}@{size}", info_isa_ov(fns[v].compiled))
            except Exception as e:
                fns.pop(v, None); fallo[v] = repr(e)[:300]
                meta["variantes_fallidas"][f"{v}@{size}"] = fallo[v]
                print(f"[{a.isa}] {size} {v} FALLO: {e}", flush=True)
        orden = list(fns)
        lat = {v: [] for v in orden}; inf = {v: [] for v in orden}
        for r in range(a.rounds):
            rot = orden[r % len(orden):] + orden[:r % len(orden)] if orden else []
            for v in rot:
                for fr in frames:
                    try:
                        t, i = _medir(fns[v], fr, size, postprocess, preprocess)
                        lat[v].append(t); inf[v].append(i)
                    except Exception as e:
                        meta["variantes_fallidas"][f"{v}@{size}"] = repr(e)[:300]; break
        base = np.mean(lat["torch_fp32"]) if lat.get("torch_fp32") else np.nan
        for v in VARIANTES:
            if v in lat and lat[v]:
                l = np.array(lat[v]); m = l.mean()
                filas.append(dict(isa=a.isa, size=size, variante=v, lat_media_ms=m, lat_p95_ms=np.percentile(l, 95),
                                  fps_max=1000 / m, inf_media_ms=np.mean(inf[v]), speedup_vs_torch_fp32=base / m,
                                  isa_respetado=("n/a" if a.isa == "native" else RESPETA[v]), n_muestras=len(l), error=""))
            else:
                filas.append(dict(isa=a.isa, size=size, variante=v, isa_respetado=("n/a" if a.isa == "native" else RESPETA[v]),
                                  error=fallo.get(v) or meta["variantes_fallidas"].get(f"{v}@{size}", "sin datos")))
        print(f"[{a.isa}] {size} listo: " + ", ".join(f"{v}={np.mean(lat[v]):.0f}ms" for v in orden if lat[v]), flush=True)
        del fns
        res = AQUI / "results"; res.mkdir(exist_ok=True)
        pd.DataFrame(filas).round(3).to_csv(res / f"latency_{a.isa}.csv", index=False)   # guardado incremental
        (res / f"meta_{a.isa}.json").write_text(json.dumps(meta, indent=1, default=str))


def _tiene(p):
    import importlib.metadata as im
    try:
        im.version(p); return True
    except Exception:
        return False


def _medir(fn, frame, size, postprocess, preprocess):
    t0 = time.perf_counter(); x = preprocess(frame, size)
    t1 = time.perf_counter(); d = fn(x)
    t2 = time.perf_counter(); postprocess(d, frame.shape[:2])
    t3 = time.perf_counter()
    return (t3 - t0) * 1e3, (t2 - t1) * 1e3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--isa", default="native", choices=["native", "avx2_vnni", "avx2"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[196, 252, 308, 364, 518])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--weights", default="random", choices=["random", "hf"])
    ap.add_argument("--models", default=str(AQUI / "models"))
    ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    if not a.child:
        lanzar_padre(a)
    hijo(a)
