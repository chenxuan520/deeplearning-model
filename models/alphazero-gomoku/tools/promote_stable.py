#!/usr/bin/env python3
"""Promote one immutable .net file to the fixed AlphaZero stable channel."""

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1]
PUBLIC_DIR = MODEL_DIR / "public"
PUBLIC_BASE = "https://azgomoku.011203.xyz"


def parse_header_bytes(data):
    if len(data) != 64 or data[:8] not in (b"XQPVRN01", b"XQPVRN02"):
        raise ValueError("not an XQPVRN01/XQPVRN02 model")
    magic = data[:8].decode("ascii")
    values = struct.unpack("<I11i2f", data[8:])
    version = values[0]
    expected_version = 2 if magic == "XQPVRN02" else 1
    if version != expected_version:
        raise ValueError("unsupported model version %d for %s" % (version, magic))
    keys = [
        "input_channels", "board_height", "board_width", "trunk_channels",
        "residual_blocks", "policy_channels", "policy_size",
        "value_channels", "value_hidden_dim", "thread_num", "rand_seed",
    ]
    config = dict(zip(keys, values[1:12]))
    config["format"] = magic
    config["version"] = version
    config["batch_norm_epsilon"] = values[12]
    config["batch_norm_momentum"] = values[13]
    return config


def expected_tensor_specs(config):
    trunk = config["trunk_channels"]
    input_channels = config["input_channels"]
    blocks = config["residual_blocks"]
    policy_channels = config["policy_channels"]
    policy_size = config["policy_size"]
    value_channels = config["value_channels"]
    value_hidden = config["value_hidden_dim"]
    cells = config["board_height"] * config["board_width"]

    if config.get("format") == "XQPVRN02":
        specs = []
        for out_ch, in_ch, k in (
            [(trunk, input_channels, 3)]
            + [(trunk, trunk, 3), (trunk, trunk, 3)] * blocks
            + [(policy_channels, trunk, 1)]
        ):
            specs.append((out_ch * in_ch * k * k, 2))
            specs.append((out_ch, 4))
        specs.append((policy_size * policy_channels * cells, 2))
        specs.append((policy_size, 4))
        specs.append((value_channels * trunk, 2))
        specs.append((value_channels, 4))
        specs.append((value_hidden * value_channels * cells, 2))
        specs.append((value_hidden, 4))
        specs.append((value_hidden, 2))
        specs.append((1, 4))
        return specs

    def conv(out_channels, in_channels, kernel):
        return [out_channels * in_channels * kernel * kernel, out_channels]

    def batch_norm(channels):
        return [channels, channels, channels, channels]

    lengths = conv(trunk, input_channels, 3) + batch_norm(trunk)
    for _ in range(blocks):
        lengths += conv(trunk, trunk, 3) + batch_norm(trunk)
        lengths += conv(trunk, trunk, 3) + batch_norm(trunk)
    lengths += conv(policy_channels, trunk, 1) + batch_norm(policy_channels)
    lengths += [policy_size * policy_channels * cells, policy_size]
    lengths += conv(value_channels, trunk, 1) + batch_norm(value_channels)
    lengths += [value_hidden * value_channels * cells, value_hidden]
    lengths += [value_hidden, 1]
    return [(length, 4) for length in lengths]


def validate_model(path):
    with path.open("rb") as source:
        header = source.read(64)
        config = parse_header_bytes(header)
        for index, (expected, elem_bytes) in enumerate(expected_tensor_specs(config)):
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ValueError("truncated tensor prefix at index %d" % index)
            count = struct.unpack("<Q", prefix)[0]
            if count != expected:
                raise ValueError("tensor %d length mismatch: %d != %d" %
                                 (index, count, expected))
            payload = source.read(count * elem_bytes)
            if len(payload) != count * elem_bytes:
                raise ValueError("truncated tensor payload at index %d" % index)
        if source.read(1):
            raise ValueError("trailing bytes after final tensor")
    return config


def stage_model(source_path):
    fd, temporary = tempfile.mkstemp(prefix=".promotion-", suffix=".net",
                                     dir=str(PUBLIC_DIR))
    digest = hashlib.sha256()
    size = 0
    try:
        with source_path.open("rb") as source, os.fdopen(fd, "wb") as output:
            before = os.fstat(source.fileno())
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            after = os.fstat(source.fileno())
            output.flush()
            os.fsync(output.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("source model changed while being staged")
        staged = Path(temporary)
        config = validate_model(staged)
        return staged, config, digest.hexdigest(), size
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "az-promote/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_sha(url):
    request = urllib.request.Request(url, headers={"User-Agent": "az-promote/1.0"})
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(request, timeout=60) as response:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def verify_online(channel, manifest, digest, size):
    channel_url = "%s/channels/%s.json?cb=%d" % (
        PUBLIC_BASE, channel, int(time.time()))
    last_error = None
    # Static Asset propagation can briefly return the previous generation or
    # a 404 immediately after Wrangler reports success. Retry the readback;
    # promotion is complete only after both pointer and immutable asset match.
    for attempt in range(12):
        try:
            online = fetch_json(channel_url + "-%d" % attempt)
            if online != manifest:
                raise ValueError("stable channel still contains older metadata")
            online_sha, online_size = fetch_sha(online["file"])
            if online_sha != digest or online_size != size:
                raise ValueError("immutable asset hash/size mismatch")
            return
        except Exception as error:  # network/HTTP/propagation mismatch
            last_error = error
            if attempt + 1 < 12:
                time.sleep(min(2 + attempt, 10))
    raise ValueError("online verification failed after retries: %s" % last_error)


def verify_online_absent(channel):
    url = "%s/channels/%s.json?cb=%d" % (
        PUBLIC_BASE, channel, int(time.time()))
    last_error = None
    for attempt in range(12):
        try:
            request = urllib.request.Request(
                url + "-%d" % attempt,
                headers={"User-Agent": "az-promote/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                raise ValueError("removed channel still returns HTTP %d" %
                                 response.status)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return
            last_error = error
        except Exception as error:
            last_error = error
        if attempt + 1 < 12:
            time.sleep(min(2 + attempt, 10))
    raise ValueError("removed channel still visible after rollback: %s" %
                     last_error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--channel", choices=("stable", "fast", "deep", "webgpu"),
                        default="stable")
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()

    model = args.model.resolve()
    if not model.is_file():
        raise SystemExit("model not found: %s" % model)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.label):
        raise SystemExit("label must match [a-z0-9][a-z0-9-]*")

    channel_file = PUBLIC_DIR / "channels" / (args.channel + ".json")
    previous_manifest = None
    if channel_file.exists():
        previous_manifest = json.loads(channel_file.read_text(encoding="utf-8"))
    template_file = channel_file if previous_manifest is not None else \
                    PUBLIC_DIR / "channels" / "stable.json"
    template_manifest = json.loads(template_file.read_text(encoding="utf-8"))
    staged, header, digest, staged_size = stage_model(model)
    manifest = dict(template_manifest)
    expected = manifest["config"]
    for key in (
        "input_channels", "board_height", "board_width", "trunk_channels",
        "residual_blocks", "policy_channels", "policy_size",
        "value_channels", "value_hidden_dim",
    ):
        if header[key] != expected[key]:
            raise SystemExit("model config mismatch for %s: %s != %s" %
                             (key, header[key], expected[key]))

    asset_name = "%s-%s.net" % (args.label, digest[:8])
    destination = PUBLIC_DIR / asset_name
    if destination.exists():
        existing = hashlib.sha256(destination.read_bytes()).hexdigest()
        if existing != digest:
            raise SystemExit("refusing to replace mismatched immutable asset")
        staged.unlink()
    else:
        os.replace(str(staged), str(destination))

    manifest.update({
        "channel": args.channel,
        "release": args.release,
        "file": "%s/%s" % (PUBLIC_BASE, asset_name),
        "sha256": digest,
        "size_bytes": staged_size,
        "variant": args.variant,
    })
    atomic_json(channel_file, manifest)

    print("asset:", destination)
    print("channel:", channel_file)
    print("sha256:", digest)

    if not args.deploy:
        return
    try:
        subprocess.run(["npx", "wrangler", "deploy"], cwd=MODEL_DIR / "worker",
                       check=True)
        verify_online(args.channel, manifest, digest, staged_size)
    except Exception:
        print("deployment verification failed; rolling channel back",
              file=sys.stderr)
        if previous_manifest is None:
            try:
                channel_file.unlink()
            except FileNotFoundError:
                pass
        else:
            atomic_json(channel_file, previous_manifest)
        subprocess.run(["npx", "wrangler", "deploy"], cwd=MODEL_DIR / "worker",
                       check=True)
        if previous_manifest is not None:
            verify_online(args.channel, previous_manifest,
                          previous_manifest["sha256"],
                          previous_manifest["size_bytes"])
        else:
            verify_online_absent(args.channel)
        raise
    print("online verification: OK")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print("promote failed:", error, file=sys.stderr)
        sys.exit(1)
