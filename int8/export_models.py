"""Exporta Depth Anything V2 Small (forma estática 1x3xHxW) a ONNX/ORT/OpenVINO en FP32 e INT8.

Uso: python export_models.py --sizes 196 252 --weights random --out /ruta/modelos
Estructura de salida: OUT/<weights>/<size>/{fp32.onnx, ort_dyn.onnx, ort_qdq.onnx, ov_fp32.xml, ov_int8.xml}
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
import torch

from dav2_common import (AQUI, SIZES_DEFAULT, frames_calib, frames_eval, load_model, preprocess, set_threads)

VARIANTES_ARCHIVO = ["fp32.onnx", "ort_dyn.onnx", "ort_qdq.onnx", "ov_fp32.xml", "ov_int8.xml"]


class Envoltura(torch.nn.Module):
    """Devuelve solo predicted_depth (tensor) para poder exportar."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(pixel_values=x, return_dict=False)[0]


def mb(path):
    p = Path(path)
    if p.suffix == ".xml":
        return (p.stat().st_size + p.with_suffix(".bin").stat().st_size) / 2**20
    return p.stat().st_size / 2**20


def export_fp32_onnx(wrap, x, path, log):
    """dynamo=True opset 18; si falla, dynamo=False opset 17."""
    try:
        torch.onnx.export(wrap, (x,), str(path), dynamo=True, opset_version=18, input_names=["pixel_values"],
                          output_names=["depth"], external_data=False)
        log["onnx_export"] = "dynamo opset18"
    except Exception as e:
        log["onnx_export_dynamo_error"] = repr(e)[:300]
        torch.onnx.export(wrap, (x,), str(path), dynamo=False, opset_version=17, input_names=["pixel_values"],
                          output_names=["depth"])
        log["onnx_export"] = "torchscript opset17"


def paridad_onnx(wrap, x, path, log):
    import onnxruntime as ort
    with torch.inference_mode():
        ref = wrap(x).numpy()
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = s.run(None, {s.get_inputs()[0].name: x.numpy()})[0]
    log["paridad_max_abs"] = float(np.abs(out - ref).max())
    log["paridad_pearson"] = float(np.corrcoef(out.ravel(), ref.ravel())[0, 1])
    log["salida_std_fp32"] = float(ref.std())
    print(f"   paridad ONNX vs torch: max abs {log['paridad_max_abs']:.3e}, pearson {log['paridad_pearson']:.8f}")


def nombres_excluir_onnx(path):
    """Conv a excluir: patch_embeddings y conv2/conv3 del head (por nombre de peso; si no, por orden)."""
    import onnx
    m = onnx.load(str(path))
    convs = [n for n in m.graph.node if n.op_type == "Conv"]
    sel = [n.name for n in convs if any(k in n.input[1] for k in ("patch_embeddings", "head.conv2", "head.conv3"))]
    if len(sel) < 3:  # fallback por orden topológico: primera y dos últimas
        sel = [convs[0].name, convs[-2].name, convs[-1].name]
    return sel


def cuantizar_ort(x_shape, fp32, dyn, qdq, size, n_calib, log):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    # 1) dinámico
    try:
        t = time.time()
        quantize_dynamic(str(fp32), str(dyn), per_channel=True, weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul"])
        log["ort_dyn_s"] = round(time.time() - t, 1)
    except Exception as e:
        log["ort_dyn_error"] = repr(e)[:400]; print("   FALLO ort_dyn:", e)
    # 2) estático QDQ
    try:
        t = time.time()
        pre = Path(str(qdq) + ".pre.onnx")
        try:
            quant_pre_process(str(fp32), str(pre))
        except Exception as e:
            log["pre_process_nota"] = "skip_symbolic_shape=True por: " + repr(e)[:200]
            quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        excl = nombres_excluir_onnx(pre)
        log["ort_qdq_excluidos"] = excl
        frames = frames_calib(n_calib)

        class Lector(CalibrationDataReader):
            def __init__(s):
                s.it = iter(frames)

            def get_next(s):
                f = next(s.it, None)
                return None if f is None else {"pixel_values": preprocess(f, size).numpy()}

        quantize_static(str(pre), str(qdq), Lector(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm", "Conv"],  # Gemm: quant_pre_process fusiona MatMul+Add en Gemm
                        nodes_to_exclude=excl, extra_options={"MatMulConstBOnly": True})
        pre.unlink(missing_ok=True)
        log["ort_qdq_s"] = round(time.time() - t, 1); log["ort_qdq_calib_frames"] = n_calib
    except Exception as e:
        log["ort_qdq_error"] = repr(e)[:400]; print("   FALLO ort_qdq:", e); traceback.print_exc()


def exportar_ov(wrap, x, d, n_calib, size, log):
    import openvino as ov
    try:
        t = time.time()
        ovm = ov.convert_model(wrap, example_input=x)
        ov.save_model(ovm, str(d / "ov_fp32.xml"), compress_to_fp16=False)
        log["ov_fp32_s"] = round(time.time() - t, 1)
    except Exception as e:
        log["ov_fp32_error"] = repr(e)[:400]; print("   FALLO ov_fp32:", e); return
    try:
        import nncf
        t = time.time()
        core = ov.Core(); ovm = core.read_model(str(d / "ov_fp32.xml"))
        convs = [op.get_friendly_name() for op in ovm.get_ordered_ops() if op.get_type_name() == "Convolution"]
        ign = convs[-2:]  # conv2 y conv3 del head
        log["ov_int8_ignorados"] = ign
        frames = frames_calib(n_calib)
        ds = nncf.Dataset(frames, lambda f: preprocess(f, size).numpy())
        q = nncf.quantize(ovm, ds, model_type=nncf.ModelType.TRANSFORMER, preset=nncf.QuantizationPreset.MIXED,
                          subset_size=n_calib, ignored_scope=nncf.IgnoredScope(names=ign))
        ov.save_model(q, str(d / "ov_int8.xml"), compress_to_fp16=False)
        log["ov_int8_s"] = round(time.time() - t, 1)
    except Exception as e:
        log["ov_int8_error"] = repr(e)[:400]; print("   FALLO ov_int8:", e); traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES_DEFAULT)
    ap.add_argument("--weights", default="random", choices=["random", "hf"])
    ap.add_argument("--out", default=str(AQUI / "models"))
    ap.add_argument("--calib", type=int, default=32, help="frames de calibración (32; reducir si tarda)")
    ap.add_argument("--force", action="store_true", help="regenerar aunque existan")
    a = ap.parse_args()
    set_threads(4)
    base = Path(a.out) / a.weights; base.mkdir(parents=True, exist_ok=True)
    res = AQUI / "results"; res.mkdir(exist_ok=True)
    model = load_model(a.weights, seed=0); wrap = Envoltura(model).eval()
    frame0 = frames_eval(1)[0]
    filas = []
    for s in a.sizes:
        d = base / str(s); d.mkdir(exist_ok=True)
        print(f"== Tamaño {s} ==")
        log_p = d / "export_log.json"
        log = json.loads(log_p.read_text()) if log_p.exists() else {}
        x = preprocess(frame0, s)
        log["input_shape"] = list(x.shape)
        fp32, dyn, qdq = d / "fp32.onnx", d / "ort_dyn.onnx", d / "ort_qdq.onnx"
        try:
            if a.force or not fp32.exists():
                export_fp32_onnx(wrap, x, fp32, log)
            paridad_onnx(wrap, x, fp32, log)
            if a.force or not (dyn.exists() and qdq.exists()):
                cuantizar_ort(x.shape, fp32, dyn, qdq, s, a.calib, log)
        except Exception as e:
            log["onnx_error"] = repr(e)[:400]; print("   FALLO ONNX:", e); traceback.print_exc()
        if a.force or not (d / "ov_int8.xml").exists():
            exportar_ov(wrap, x, d, a.calib, s, log)
        log_p.write_text(json.dumps(log, indent=1))
        for v in VARIANTES_ARCHIVO:
            p = d / v
            filas.append((s, v.rsplit(".", 1)[0], round(mb(p), 2) if p.exists() else ""))
    # sizes.csv (se acumula con ejecuciones previas)
    import csv
    csv_p = res / f"sizes_{a.weights}.csv"
    prev = {}
    if csv_p.exists():
        for r in csv.DictReader(open(csv_p)):
            prev[(int(r["size"]), r["variante"])] = r["MB"]
    for s, v, m in filas:
        prev[(s, v)] = m
    with open(csv_p, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["size", "variante", "MB"])
        for (s, v), m in sorted(prev.items()):
            w.writerow([s, v, m])
    print("sizes ->", csv_p)


if __name__ == "__main__":
    main()
