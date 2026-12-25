#!/usr/bin/env python3
"""
Exports official MIT-licensed Artoriuz/ArtCNN ONNX models into compact 32-bit aligned
FP16 weight packs (`RVS1`) for Radeon VSR's WebGPU YCbCr Luma compute shader.

Models exported (MIT License, Copyright (c) 2024 Joao Chrisostomo):
  - ArtCNN_C4F16_DN  (Q1 Eco, ~24 KB FP16)
  - ArtCNN_C4F32_DN  (Q2/Q3/Q4, ~94 KB FP16; Q4 adds strong 8x8 deblocking because
                      ArtCNN_C4F32_JPEG420 is not published upstream)

Also verifies mathematical equivalence of the packed FP16 layout against PyTorch Conv2d
and records SHA-256 checksums in `models/manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "extension" / "assets"
MANIFEST_PATH = REPO_ROOT / "models" / "manifest.json"

BASE_RAW_URL = "https://raw.githubusercontent.com/Artoriuz/ArtCNN/main"

ARTCNN_MODELS = [
    {
        "id": "ArtCNN_C4F16_DN",
        "tier": "Q1",
        "onnx_rel_path": "ONNX/ArtCNN_C4F16_DN.onnx",
        "out_bin": "artcnn_c4f16_dn.bin",
        "filters": 16,
        "license": "MIT (Artoriuz/ArtCNN)",
    },
    {
        "id": "ArtCNN_C4F32_DN",
        "tier": "Q2/Q3/Q4",
        "onnx_rel_path": "ONNX/ArtCNN_C4F32_DN.onnx",
        "out_bin": "artcnn_c4f32_dn.bin",
        "filters": 32,
        "license": "MIT (Artoriuz/ArtCNN)",
    },
]

RVS1_MAGIC = 0x31535652  # "RVS1" little-endian
RVS1_VERSION = 1


# ---------------------------------------------------------------------------
# Minimal zero-dependency ONNX Protobuf reader (ModelProto -> GraphProto -> TensorProto)
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, idx: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7


def _iter_proto_fields(buf: bytes):
    idx = 0
    end = len(buf)
    while idx < end:
        tag, idx = _read_varint(buf, idx)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            v, idx = _read_varint(buf, idx)
            yield field_num, wire_type, v
        elif wire_type == 1:
            yield field_num, wire_type, buf[idx : idx + 8]
            idx += 8
        elif wire_type == 2:
            length, idx = _read_varint(buf, idx)
            yield field_num, wire_type, buf[idx : idx + length]
            idx += length
        elif wire_type == 5:
            yield field_num, wire_type, buf[idx : idx + 4]
            idx += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_tensor_proto(buf: bytes) -> Tuple[str, np.ndarray]:
    dims: List[int] = []
    data_type = 0
    name = ""
    raw_data = b""
    float_data: List[float] = []

    for fn, wt, val in _iter_proto_fields(buf):
        if fn == 1 and wt == 0:
            dims.append(val)
        elif fn == 1 and wt == 2:
            j = 0
            while j < len(val):
                d, j = _read_varint(val, j)
                dims.append(d)
        elif fn == 2:
            data_type = val
        elif fn == 4 and wt == 2:
            float_data.extend(struct.unpack(f"<{len(val) // 4}f", val))
        elif fn == 4 and wt == 5:
            float_data.append(struct.unpack("<f", val)[0])
        elif fn == 8:
            name = val.decode("utf-8")
        elif fn == 9:
            raw_data = val

    if data_type != 1:  # ONNX TensorProto.FLOAT = 1
        raise ValueError(f"Unexpected tensor dtype {data_type} for {name}")

    if raw_data:
        arr = np.frombuffer(raw_data, dtype=np.float32).copy()
    else:
        arr = np.array(float_data, dtype=np.float32)

    return name, arr.reshape(dims) if dims else arr.reshape(())


def parse_artcnn_onnx(onnx_bytes: bytes) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Extracts the 7 ordered Conv2d (weight, bias) pairs from an ArtCNN C4F* ONNX model."""
    conv_nodes: List[Tuple[str, str]] = []
    initializers: Dict[str, np.ndarray] = {}

    for fn, _, val in _iter_proto_fields(onnx_bytes):
        if fn != 7:  # ModelProto.graph
            continue
        for gfn, _, gval in _iter_proto_fields(val):
            if gfn == 1:  # GraphProto.node
                op_type = ""
                inputs: List[str] = []
                for nfn, _, nval in _iter_proto_fields(gval):
                    if nfn == 1:
                        inputs.append(nval.decode("utf-8"))
                    elif nfn == 4:
                        op_type = nval.decode("utf-8")
                if op_type == "Conv":
                    if len(inputs) < 3:
                        raise ValueError(f"Conv node missing bias input: {inputs}")
                    conv_nodes.append((inputs[1], inputs[2]))
            elif gfn == 5:  # GraphProto.initializer
                tname, tarr = _parse_tensor_proto(gval)
                initializers[tname] = tarr

    if len(conv_nodes) != 7:
        raise ValueError(f"Expected exactly 7 Conv layers in ArtCNN C4F*, found {len(conv_nodes)}")

    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    for w_name, b_name in conv_nodes:
        w = initializers[w_name]
        b = initializers[b_name]
        layers.append((w, b))
    return layers


# ---------------------------------------------------------------------------
# RVS1 WebGPU vec4<f16> packer
# ---------------------------------------------------------------------------
def pack_artcnn_rvs1(layers: List[Tuple[np.ndarray, np.ndarray]], filters: int) -> bytes:
    """
    Packs 7 ArtCNN Conv2d layers into vec4<f16> aligned binary format (`RVS1`).

    Header: 8 x u32 (32 bytes = 4 vec4<f16> units):
      [magic, version, filters, groups, num_hidden, off_l0_v4, off_hidden_v4, off_l6_v4]

    All offsets are in `vec4<f16>` units (8 bytes each) measured from the start of the
    weight payload (immediately after the 32-byte header).

    Layout of weight payload (`array<vec4<f16>>` in WGSL):
      - Layer 0 (1 -> F, 3x3):
          For og in 0..G:
            bias[og]: 1 vec4<f16>
            weights[og, ky, kx]: 9 vec4<f16> (ky in 0..3, kx in 0..3)
          Total = G * 10 vec4<f16>
      - Hidden layers l in 0..5 (F -> F, 3x3):
          For each l:
            biases[og]: G vec4<f16>
            For og in 0..G:
              For ig in 0..G:
                For ky in 0..3:
                  For kx in 0..3:
                    4 columns vec4<f16> of mat4x4<f16> (col c = W[og*4..+4, ig*4+c, ky, kx])
          Stride per hidden layer = G + G * G * 9 * 4 vec4<f16>
      - Layer 6 (F -> 4, 3x3):
          bias: 1 vec4<f16>
          For ig in 0..G:
            For ky in 0..3:
              For kx in 0..3:
                4 columns vec4<f16> of mat4x4<f16> (col c = W[0..4, ig*4+c, ky, kx])
          Total = 1 + G * 9 * 4 vec4<f16>
    """
    assert filters % 4 == 0
    g = filters // 4
    vec4_chunks: List[np.ndarray] = []

    # Validate shapes
    w0, b0 = layers[0]
    assert w0.shape == (filters, 1, 3, 3) and b0.shape == (filters,), f"L0 shape mismatch: {w0.shape}"
    for i in range(1, 6):
        wi, bi = layers[i]
        assert wi.shape == (filters, filters, 3, 3) and bi.shape == (filters,), f"L{i} shape mismatch: {wi.shape}"
    w6, b6 = layers[6]
    assert w6.shape == (4, filters, 3, 3) and b6.shape == (4,), f"L6 shape mismatch: {w6.shape}"

    # Layer 0
    off_l0 = 0
    for og in range(g):
        vec4_chunks.append(b0[og * 4 : og * 4 + 4])
        for ky in range(3):
            for kx in range(3):
                vec4_chunks.append(w0[og * 4 : og * 4 + 4, 0, ky, kx])

    # Hidden layers 1..5
    off_hidden = len(vec4_chunks)
    for l_idx in range(1, 6):
        wl, bl = layers[l_idx]
        for og in range(g):
            vec4_chunks.append(bl[og * 4 : og * 4 + 4])
        for og in range(g):
            for ig in range(g):
                for ky in range(3):
                    for kx in range(3):
                        for c in range(4):
                            vec4_chunks.append(wl[og * 4 : og * 4 + 4, ig * 4 + c, ky, kx])

    # Layer 6
    off_l6 = len(vec4_chunks)
    vec4_chunks.append(b6[0:4])
    for ig in range(g):
        for ky in range(3):
            for kx in range(3):
                for c in range(4):
                    vec4_chunks.append(w6[0:4, ig * 4 + c, ky, kx])

    stacked_f16 = np.stack(vec4_chunks, axis=0).astype(np.float16)
    assert stacked_f16.shape[1] == 4

    header = struct.pack(
        "<8I",
        RVS1_MAGIC,
        RVS1_VERSION,
        filters,
        g,
        5,
        off_l0,
        off_hidden,
        off_l6,
    )
    return header + stacked_f16.tobytes()


def verify_packed_against_reference(
    layers: List[Tuple[np.ndarray, np.ndarray]], packed: bytes, filters: int
) -> float:
    """
    Runs a tiny 8x8 forward pass comparing exact NumPy/FP32 reference convolution
    against unpacking the exact `RVS1` FP16 buffer layout (same indexing WGSL uses).
    """
    magic, ver, f_hdr, g, num_hidden, off_l0, off_hidden, off_l6 = struct.unpack_from("<8I", packed, 0)
    assert magic == RVS1_MAGIC and ver == RVS1_VERSION and f_hdr == filters and num_hidden == 5
    w_v4 = np.frombuffer(packed[32:], dtype=np.float16).reshape(-1, 4).astype(np.float32)

    rng = np.random.default_rng(42)
    h, w = 8, 8
    y_in = rng.uniform(0.0, 1.0, size=(1, h, w)).astype(np.float32)

    def conv3x3_ref(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        oc, ic, _, _ = weight.shape
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
        out = np.zeros((oc, h, w), dtype=np.float32)
        for ky in range(3):
            for kx in range(3):
                patch = padded[:, ky : ky + h, kx : kx + w]
                out += np.tensordot(weight[:, :, ky, kx], patch, axes=([1], [0]))
        return out + bias[:, None, None]

    # Reference FP32 forward
    skip_ref = conv3x3_ref(y_in, *layers[0])
    x_ref = skip_ref
    for i in range(1, 5):
        x_ref = np.maximum(conv3x3_ref(x_ref, *layers[i]), 0.0)
    x_ref = conv3x3_ref(x_ref, *layers[5]) + skip_ref
    out_ref = np.clip(conv3x3_ref(x_ref, *layers[6]), 0.0, 1.0)

    # Unpacked RVS1 forward (exact WGSL indexing)
    y_pad = np.pad(y_in[0], ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    skip_wgsl = np.zeros((g, h, w, 4), dtype=np.float32)
    for og in range(g):
        base = off_l0 + og * 10
        acc = np.broadcast_to(w_v4[base], (h, w, 4)).copy()
        for ky in range(3):
            for kx in range(3):
                w_tap = w_v4[base + 1 + ky * 3 + kx]
                acc += y_pad[ky : ky + h, kx : kx + w, None] * w_tap[None, None, :]
        skip_wgsl[og] = acc

    x_wgsl = skip_wgsl.copy()
    hidden_stride = g + g * g * 9 * 4
    for l_idx in range(5):
        l_base = off_hidden + l_idx * hidden_stride
        x_pad = np.pad(x_wgsl, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        nxt = np.zeros_like(x_wgsl)
        for og in range(g):
            acc = np.broadcast_to(w_v4[l_base + og], (h, w, 4)).copy()
            for ig in range(g):
                for ky in range(3):
                    for kx in range(3):
                        m_base = l_base + g + ((og * g + ig) * 9 + ky * 3 + kx) * 4
                        cols = w_v4[m_base : m_base + 4]  # shape (4, 4): cols[c] = column c
                        inp = x_pad[ig, ky : ky + h, kx : kx + w]  # (h, w, 4)
                        # mat4x4(col0..col3) * inp = sum_c cols[c] * inp[..., c]
                        acc += np.einsum("hwc,cr->hwr", inp, cols)
            if l_idx < 4:
                acc = np.maximum(acc, 0.0)
            else:
                acc = acc + skip_wgsl[og]
            nxt[og] = acc
        x_wgsl = nxt

    # Layer 6
    x_pad = np.pad(x_wgsl, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    out_wgsl = np.broadcast_to(w_v4[off_l6], (h, w, 4)).copy()
    for ig in range(g):
        for ky in range(3):
            for kx in range(3):
                m_base = off_l6 + 1 + (ig * 9 + ky * 3 + kx) * 4
                cols = w_v4[m_base : m_base + 4]
                inp = x_pad[ig, ky : ky + h, kx : kx + w]
                out_wgsl += np.einsum("hwc,cr->hwr", inp, cols)
    out_wgsl = np.clip(out_wgsl, 0.0, 1.0).transpose(2, 0, 1)  # (4, h, w)

    max_err = float(np.max(np.abs(out_ref - out_wgsl)))
    if max_err >= 5e-3:
        raise AssertionError(f"Packed FP16 verification failed: max_abs_err={max_err:.6f}")
    return max_err


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "webgpu_models": {},
        "directml_models": {},
    }

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for entry in ARTCNN_MODELS:
            url = f"{BASE_RAW_URL}/{entry['onnx_rel_path']}"
            print(f"[ArtCNN] Downloading {entry['id']} from {url} ...")
            resp = client.get(url)
            resp.raise_for_status()
            onnx_bytes = resp.content
            onnx_sha256 = hashlib.sha256(onnx_bytes).hexdigest()

            layers = parse_artcnn_onnx(onnx_bytes)
            packed = pack_artcnn_rvs1(layers, entry["filters"])
            max_err = verify_packed_against_reference(layers, packed, entry["filters"])

            out_path = ASSETS_DIR / entry["out_bin"]
            out_path.write_bytes(packed)
            bin_sha256 = hashlib.sha256(packed).hexdigest()

            manifest["webgpu_models"][entry["id"]] = {
                "tier": entry["tier"],
                "file": f"assets/{entry['out_bin']}",
                "size_bytes": len(packed),
                "filters": entry["filters"],
                "scale": 2,
                "sha256": bin_sha256,
                "source_url": url,
                "source_onnx_sha256": onnx_sha256,
                "license": entry["license"],
                "verified_max_fp16_abs_err": round(max_err, 6),
            }
            print(
                f"  -> Wrote {out_path.name} ({len(packed):,} bytes, "
                f"sha256={bin_sha256[:12]}..., max_fp16_err={max_err:.6f})"
            )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ArtCNN] Manifest written to {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
