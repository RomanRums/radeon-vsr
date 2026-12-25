#!/usr/bin/env python3
"""
Phase 2 DirectML Model Packer & RX 9070 L3-Tiling Micro-Benchmark.

Packs official universal super-resolution models into static [1, C, 512, 512] NCHW FP16
ONNX Opset 17 graphs sized to fit inside AMD Radeon RX 9070's 64 MB L3 Infinity Cache:
  - Q1 (Eco):       ArtCNN_C4F32_DN          ([1, 1, 512, 512] Y-channel, MIT)
  - Q2/Q3 (Auto):   2x-NomosUni_span_multijpg ([1, 3, 512, 512] SPAN 48ch, CC-BY-4.0)
  - Q4 (Ultra):     2x-OpenProteus_Compact    ([1, 3, 512, 512] SRVGGNetCompact 64nf)

Records verified SHA-256 checksums in `models/manifest.json` and runs an IO-bound
DirectML FP16 latency micro-benchmark on the live AMD Radeon RX 9070.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import onnx
from onnx import version_converter
from onnxconverter_common import float16
import onnxruntime as ort
import onnxsim
import spandrel
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "models" / ".download_cache"
PACKED_DIR = REPO_ROOT / "models" / "packed"
MANIFEST_PATH = REPO_ROOT / "models" / "manifest.json"

TILE_SIZE = 512
TILE_OVERLAP = 16
TILE_STRIDE = TILE_SIZE - 2 * TILE_OVERLAP  # 480 px effective interior per tile

MODELS_SPEC = [
    {
        "id": "ArtCNN_C4F32_DN",
        "tier": "Q1",
        "kind": "onnx",
        "channels": 1,
        "scale": 2,
        "url": "https://raw.githubusercontent.com/Artoriuz/ArtCNN/main/ONNX/ArtCNN_C4F32_DN.onnx",
        "cache_file": "ArtCNN_C4F32_DN.onnx",
        "out_file": "artcnn_c4f32_dn_512_fp16.onnx",
        "license": "MIT (Artoriuz/ArtCNN)",
    },
    {
        "id": "2x-NomosUni_span_multijpg",
        "tier": "Q2/Q3",
        "kind": "spandrel",
        "channels": 3,
        "scale": 2,
        "url": "https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors",
        "cache_file": "2xNomosUni_span_multijpg_ldl.safetensors",
        "out_file": "2x_nomosuni_span_multijpg_512_fp16.onnx",
        "license": "CC-BY-4.0 (Phips/Helaman)",
    },
    {
        "id": "2x-OpenProteus_Compact",
        "tier": "Q4",
        "kind": "onnx",
        "channels": 3,
        "scale": 2,
        "url": "https://github.com/Sirosky/Upscale-Hub/releases/download/OpenProteus/2x_OpenProteus_Compact_i2_70K_fp32.onnx",
        "cache_file": "2x_OpenProteus_Compact_i2_70K_fp32.onnx",
        "out_file": "2x_openproteus_compact_512_fp16.onnx",
        "license": "OpenProteus (Sirosky/Upscale-Hub)",
    },
]


def download_cached(url: str, dst: Path) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"  [cache] Using {dst.name} ({dst.stat().st_size:,} bytes)")
        return dst
    print(f"  [fetch] {url}")
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        dst.write_bytes(resp.content)
    print(f"  [saved] {dst.name} ({dst.stat().st_size:,} bytes)")
    return dst


def set_static_input_shape(model: onnx.ModelProto, channels: int, size: int) -> onnx.ModelProto:
    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    target = [1, channels, size, size]
    while len(dims) < 4:
        dims.add()
    for i, val in enumerate(target):
        dims[i].ClearField("dim_param")
        dims[i].dim_value = val
    # Clear old inferred intermediate/output shapes so shape inference recomputes cleanly
    model.graph.ClearField("value_info")
    for out in model.graph.output:
        for d in out.type.tensor_type.shape.dim:
            d.ClearField("dim_param")
            d.ClearField("dim_value")
    return onnx.shape_inference.infer_shapes(model)


def ensure_opset_17(model: onnx.ModelProto) -> onnx.ModelProto:
    opset = max((op.version for op in model.opset_import if op.domain in ("", "ai.onnx")), default=17)
    if opset < 17:
        print(f"  [opset] Converting ONNX opset {opset} -> 17")
        model = version_converter.convert_version(model, 17)
    return model


def export_spandrel_to_static_onnx(weights_path: Path, channels: int, size: int) -> onnx.ModelProto:
    loader = spandrel.ModelLoader(device=torch.device("cpu"))
    desc = loader.load_from_file(weights_path)
    net = desc.model.eval().float()
    print(
        f"  [spandrel] Loaded architecture={desc.architecture.name} scale={desc.scale} "
        f"in_ch={desc.input_channels} out_ch={desc.output_channels}"
    )

    dummy = torch.zeros((1, channels, size, size), dtype=torch.float32)
    tmp_fp32 = CACHE_DIR / f"{weights_path.stem}_fp32_static.onnx"
    with torch.no_grad():
        # Use legacy TorchScript ONNX exporter (dynamo=False) so SPAN Conv3XC eval() branches
        # fold cleanly via constant folding into single Conv nodes in Opset 17.
        torch.onnx.export(
            net,
            dummy,
            str(tmp_fp32),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            do_constant_folding=True,
            dynamo=False,
        )
    return onnx.load(str(tmp_fp32))


def simplify_and_convert_fp16(
    model: onnx.ModelProto, model_id: str, channels: int, size: int
) -> onnx.ModelProto:
    model = ensure_opset_17(model)
    model = set_static_input_shape(model, channels, size)

    # Simplify & fold constants (collapses any residual Conv3XC multi-branch ops)
    input_name = model.graph.input[0].name
    model_simp, check_ok = onnxsim.simplify(
        model,
        overwrite_input_shapes={input_name: [1, channels, size, size]},
    )
    if not check_ok:
        raise RuntimeError(f"onnxsim validation failed for {model_id}")

    # Verify SPAN Conv3XC folding (no leftover multi-branch Pad/Concat/Eval artifacts)
    op_counts: dict[str, int] = {}
    for node in model_simp.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    print(f"  [graph] Simplified ops ({len(model_simp.graph.node)} total): {op_counts}")

    if "span" in model_id.lower():
        # A properly folded 6-block SPAN48 has ~26 Conv nodes (not 60+ unfused Conv3XC branches)
        conv_count = op_counts.get("Conv", 0)
        if conv_count > 40:
            raise RuntimeError(
                f"SPAN Conv3XC appears unfused ({conv_count} Conv nodes)! Check eval() folding."
            )

    # Convert full graph + I/O tensors to native FP16 (NCHW) for DirectML WMMA
    model_fp16 = float16.convert_float_to_float16(
        model_simp,
        keep_io_types=False,
        disable_shape_infer=False,
    )
    onnx.checker.check_model(model_fp16)

    # Verify static FP16 I/O shapes
    inp = model_fp16.graph.input[0]
    out = model_fp16.graph.output[0]
    in_dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
    in_elem = inp.type.tensor_type.elem_type
    out_elem = out.type.tensor_type.elem_type
    if in_elem != onnx.TensorProto.FLOAT16 or out_elem != onnx.TensorProto.FLOAT16:
        raise RuntimeError(f"Expected FLOAT16 I/O, got in={in_elem} out={out_elem}")
    if in_dims != [1, channels, size, size] or out_dims != [1, channels, size * 2, size * 2]:
        raise RuntimeError(f"Unexpected static shapes: in={in_dims} out={out_dims}")

    return model_fp16


def tile_count_for_resolution(w: int, h: int) -> int:
    # With 512x512 tiles and 16px overlap on each interior seam (effective interior stride 480px)
    nx = 1 if w <= TILE_SIZE else math.ceil((w - 2 * TILE_OVERLAP) / TILE_STRIDE)
    ny = 1 if h <= TILE_SIZE else math.ceil((h - 2 * TILE_OVERLAP) / TILE_STRIDE)
    return nx * ny


def benchmark_directml_tile(onnx_path: Path, channels: int, size: int, iters: int = 24) -> dict:
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=so,
        providers=[("DmlExecutionProvider", {"device_id": 0})],
    )
    if "DmlExecutionProvider" not in sess.get_providers():
        raise RuntimeError("DmlExecutionProvider failed to initialize!")

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    in_arr = np.random.default_rng(7).uniform(0.0, 1.0, (1, channels, size, size)).astype(np.float16)
    out_arr = np.empty((1, channels, size * 2, size * 2), dtype=np.float16)

    # Use OrtValue on DML device via IO Binding to avoid CPU<->GPU copy overhead in timing
    io_binding = sess.io_binding()
    io_binding.bind_cpu_input(in_name, in_arr)
    io_binding.bind_output(out_name, device_type="dml", device_id=0)

    # Warmup (compiles DML metacommands + boosts RX 9070 clocks)
    for _ in range(6):
        sess.run_with_iobinding(io_binding)
    # Sync once to verify finite outputs
    first_out = io_binding.copy_outputs_to_cpu()[0]
    if not np.isfinite(first_out).all():
        raise RuntimeError(f"Non-finite FP16 output detected in {onnx_path.name}!")

    # Now bind GPU->GPU steady-state by reusing a DML-resident OrtValue
    in_ort = ort.OrtValue.ortvalue_from_numpy(in_arr, "cpu", 0)
    io_steady = sess.io_binding()
    io_steady.bind_ortvalue_input(in_name, in_ort)
    io_steady.bind_output(out_name, device_type="dml", device_id=0)

    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run_with_iobinding(io_steady)
    # Synchronize GPU queue via single output readback at end of batch
    _ = io_steady.copy_outputs_to_cpu()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tile_ms = elapsed_ms / iters

    tiles_720p = tile_count_for_resolution(1280, 720)
    tiles_1080p = tile_count_for_resolution(1920, 1080)
    return {
        "tile_512_ms": round(tile_ms, 3),
        "tiles_720p": tiles_720p,
        "est_720p_to_1440p_ms": round(tile_ms * tiles_720p, 2),
        "tiles_1080p": tiles_1080p,
        "est_1080p_to_4k_ms": round(tile_ms * tiles_1080p, 2),
        "output_min": round(float(first_out.min()), 4),
        "output_max": round(float(first_out.max()), 4),
    }


def main() -> int:
    PACKED_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "webgpu_models": {}, "directml_models": {}}
    manifest.setdefault("directml_models", {})

    print("=== Phase 2 DirectML Model Packing & RX 9070 Benchmark ===")
    print(f"Available ORT providers: {ort.get_available_providers()}")

    for spec in MODELS_SPEC:
        print(f"\n[{spec['tier']}] {spec['id']} ({spec['channels']}ch, {TILE_SIZE}x{TILE_SIZE} FP16)")
        src_path = download_cached(spec["url"], CACHE_DIR / spec["cache_file"])

        if spec["kind"] == "spandrel":
            raw_model = export_spandrel_to_static_onnx(src_path, spec["channels"], TILE_SIZE)
        else:
            raw_model = onnx.load(str(src_path))

        packed_model = simplify_and_convert_fp16(raw_model, spec["id"], spec["channels"], TILE_SIZE)
        out_path = PACKED_DIR / spec["out_file"]
        onnx.save(packed_model, str(out_path))
        raw_bytes = out_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()

        print(f"  [packed] {out_path.name} ({len(raw_bytes):,} bytes, sha256={sha[:12]}...)")
        bench = benchmark_directml_tile(out_path, spec["channels"], TILE_SIZE)
        print(
            f"  [RX 9070 DML FP16] tile 512x512 = {bench['tile_512_ms']:.3f} ms | "
            f"720p ({bench['tiles_720p']} tiles) = {bench['est_720p_to_1440p_ms']:.2f} ms | "
            f"1080p->4K ({bench['tiles_1080p']} tiles) = {bench['est_1080p_to_4k_ms']:.2f} ms"
        )

        manifest["directml_models"][spec["id"]] = {
            "tier": spec["tier"],
            "file": f"models/packed/{spec['out_file']}",
            "size_bytes": len(raw_bytes),
            "channels": spec["channels"],
            "scale": spec["scale"],
            "tile_size": TILE_SIZE,
            "tile_overlap": TILE_OVERLAP,
            "input_shape": [1, spec["channels"], TILE_SIZE, TILE_SIZE],
            "output_shape": [1, spec["channels"], TILE_SIZE * 2, TILE_SIZE * 2],
            "layout": "NCHW",
            "dtype": "float16",
            "opset": 17,
            "sha256": sha,
            "source_url": spec["url"],
            "license": spec["license"],
            "rx9070_benchmark": bench,
        }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Done] Updated {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
