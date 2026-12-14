#!/usr/bin/env python3
"""Export an XQPVRN01 checkpoint into XQPVRN02 (FP16 weights, fused Conv+BN).

Layout of XQPVRN02:
  - Header (64 bytes): magic b"XQPVRN02", uint32 version=2, 11 int32 config
    fields, 2 float32 fields (eps, momentum) -- exact mirror of XQPVRN01.
  - 30 (weight, bias) tensor pairs for PolicyValueResNet(blocks=B):
      stem.conv
      block[0..B-1].conv1, block[0..B-1].conv2
      policy.conv, policy.fc
      value.conv, value.hidden, value.output
    Wait: total layers = 1 + 2*B + 5 (e.g. B=12 -> 30 layers, 60 tensors).
    Each vector is prefixed with uint64 count:
      - *.weight serialized as little-endian float16 (<f2)
      - *.bias   serialized as little-endian float32 (<f4)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

MAGIC_V1 = b"XQPVRN01"
MAGIC_V2 = b"XQPVRN02"
HEADER_FMT = "<I11i2f"


def _read_exact(fp, size: int) -> bytes:
    buf = fp.read(size)
    if len(buf) != size:
        raise EOFError(f"unexpected EOF: wanted {size}, got {len(buf)}")
    return buf


def _read_vec(fp) -> np.ndarray:
    (count,) = struct.unpack("<Q", _read_exact(fp, 8))
    data = _read_exact(fp, count * 4)
    return np.frombuffer(data, dtype="<f4").astype(np.float32).copy()


def _write_vec_f16(fp, arr: np.ndarray) -> None:
    flat16 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1).astype("<f2")
    fp.write(struct.pack("<Q", flat16.size))
    fp.write(flat16.tobytes())


def _write_vec_f32(fp, arr: np.ndarray) -> None:
    flat32 = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
    fp.write(struct.pack("<Q", flat32.size))
    fp.write(flat32.tobytes())


def _fuse_conv_bn(conv_w: np.ndarray, conv_b: np.ndarray,
                  gamma: np.ndarray, beta: np.ndarray,
                  mean: np.ndarray, var: np.ndarray,
                  eps: float, out_channels: int) -> tuple[np.ndarray, np.ndarray]:
    inv = 1.0 / np.sqrt(var.astype(np.float64) + float(eps))
    scale = gamma.astype(np.float64) * inv
    w64 = conv_w.astype(np.float64).reshape(out_channels, -1) * scale[:, None]
    b64 = beta.astype(np.float64) + (conv_b.astype(np.float64) - mean.astype(np.float64)) * scale
    return w64.reshape(-1).astype(np.float32), b64.astype(np.float32)


def convert_v1_to_v2(src_path: Path, dst_dir: Path, out_name: str | None = None) -> tuple[Path, str, int]:
    with src_path.open("rb") as fp:
        magic = _read_exact(fp, 8)
        if magic != MAGIC_V1:
            raise ValueError(f"{src_path}: expected {MAGIC_V1!r}, got {magic!r}")
        raw_hdr = _read_exact(fp, struct.calcsize(HEADER_FMT))
        vals = struct.unpack(HEADER_FMT, raw_hdr)
        version = vals[0]
        if version != 1:
            raise ValueError(f"{src_path}: expected version 1, got {version}")
        keys = (
            "input_channels", "board_height", "board_width", "trunk_channels",
            "residual_blocks", "policy_channels", "policy_size",
            "value_channels", "value_hidden_dim", "thread_num", "rand_seed",
        )
        cfg = dict(zip(keys, vals[1:12]))
        eps, mom = vals[12], vals[13]
        cells = cfg["board_height"] * cfg["board_width"]

        layers: list[tuple[np.ndarray, np.ndarray]] = []

        def read_conv_bn(out_ch: int, in_ch: int, k: int) -> None:
            cw = _read_vec(fp)
            cb = _read_vec(fp)
            exp_w = out_ch * in_ch * k * k
            if cw.size != exp_w or cb.size != out_ch:
                raise ValueError(f"conv shape mismatch: w={cw.size}/{exp_w}, b={cb.size}/{out_ch}")
            gamma = _read_vec(fp)
            beta = _read_vec(fp)
            mean = _read_vec(fp)
            var = _read_vec(fp)
            if not (gamma.size == beta.size == mean.size == var.size == out_ch):
                raise ValueError("bn shape mismatch")
            layers.append(_fuse_conv_bn(cw, cb, gamma, beta, mean, var, eps, out_ch))

        def read_linear(out_dim: int, in_dim: int) -> None:
            lw = _read_vec(fp)
            lb = _read_vec(fp)
            if lw.size != out_dim * in_dim or lb.size != out_dim:
                raise ValueError(f"linear shape mismatch: w={lw.size}/{out_dim*in_dim}, b={lb.size}/{out_dim}")
            layers.append((lw, lb))

        trunk = cfg["trunk_channels"]
        read_conv_bn(trunk, cfg["input_channels"], 3)
        for _ in range(cfg["residual_blocks"]):
            read_conv_bn(trunk, trunk, 3)
            read_conv_bn(trunk, trunk, 3)
        read_conv_bn(cfg["policy_channels"], trunk, 1)
        read_linear(cfg["policy_size"], cfg["policy_channels"] * cells)
        read_conv_bn(cfg["value_channels"], trunk, 1)
        read_linear(cfg["value_hidden_dim"], cfg["value_channels"] * cells)
        read_linear(1, cfg["value_hidden_dim"])

        if fp.read(1):
            raise ValueError(f"{src_path}: trailing bytes")

    dst_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".export-v2-", suffix=".net", dir=str(dst_dir))
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(MAGIC_V2)
            out.write(struct.pack(HEADER_FMT, 2, *[cfg[k] for k in keys], eps, mom))
            for w, b in layers:
                if not np.all(np.isfinite(w)) or np.max(np.abs(w)) > 65000.0:
                    raise ValueError("weight overflows float16")
                _write_vec_f16(out, w)
                _write_vec_f32(out, b)
            out.flush()
            os.fsync(out.fileno())
        data = Path(tmp_path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        size = len(data)
        if out_name:
            final_name = out_name
        else:
            final_name = f"{src_path.stem.rsplit('-', 1)[0]}-fp16-{digest[:8]}.net"
        final_path = dst_dir / final_name
        os.replace(tmp_path, final_path)
        os.chmod(final_path, 0o644)
        return final_path, digest, size
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    out_path, digest, size = convert_v1_to_v2(args.src.resolve(), args.out_dir.resolve(), args.name)
    print(f"OUT={out_path}")
    print(f"SHA256={digest}")
    print(f"SIZE={size}")


if __name__ == "__main__":
    main()
