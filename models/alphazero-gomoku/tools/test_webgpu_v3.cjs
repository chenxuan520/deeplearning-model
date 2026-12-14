#!/usr/bin/env node
"use strict";

const assert = require("assert");
const crypto = require("crypto");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const v3 = require("./alphazero-gomoku-v3.src.js");
const v2 = require(path.join(ROOT, "public/alphazero-gomoku-v2-8ec18530.js"));

function toArrayBuffer(buf) {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

// Pure-JS bit-exact execution mirror of WGSL_IM2COL + WGSL_SGEMM + NCHW head linear
function runWgslMirrorBatch(model, inputsHwc, batchCount) {
  const CELLS = 225;
  const M = batchCount * CELLS;

  function im2col3x3(src, cin) {
    const kDim = 9 * cin;
    const total = M * kDim;
    const col = new Float32Array(total);
    for (let idx = 0; idx < total; idx++) {
      const row = (idx / kDim) | 0;
      const k = idx - row * kDim;
      const b = (row / 225) | 0;
      const pos = row - b * 225;
      const r = (pos / 15) | 0;
      const c = pos - r * 15;
      const tap = (k / cin) | 0;
      const ic = k - tap * cin;
      const kr = (tap / 3) | 0;
      const kc = tap - kr * 3;
      const ir = r + kr - 1;
      const jc = c + kc - 1;
      let val = 0.0;
      if (ir >= 0 && ir < 15 && jc >= 0 && jc < 15) {
        const srcRow = b * 225 + ir * 15 + jc;
        val = src[srcRow * cin + ic];
      }
      col[idx] = val;
    }
    return col;
  }

  function sgemmFused(A, W, Bias, Res, kDim, nDim, hasRes, doRelu) {
    const Y = new Float32Array(M * nDim);
    const tileA = new Float32Array(16 * 16);
    const tileW = new Float32Array(16 * 16);
    const tilesX = Math.ceil(nDim / 16);
    const tilesY = Math.ceil(M / 16);
    const numTiles = Math.ceil(kDim / 16);

    for (let wy = 0; wy < tilesY; wy++) {
      for (let wx = 0; wx < tilesX; wx++) {
        const acc = new Float32Array(16 * 16);
        for (let t = 0; t < numTiles; t++) {
          for (let ly = 0; ly < 16; ly++) {
            const row = wy * 16 + ly;
            for (let lx = 0; lx < 16; lx++) {
              const col = wx * 16 + lx;
              const kA = t * 16 + lx;
              const kW = t * 16 + ly;
              tileA[ly * 16 + lx] = (row < M && kA < kDim) ? A[row * kDim + kA] : 0.0;
              tileW[ly * 16 + lx] = (kW < kDim && col < nDim) ? W[kW * nDim + col] : 0.0;
            }
          }
          for (let ly = 0; ly < 16; ly++) {
            for (let lx = 0; lx < 16; lx++) {
              let s = acc[ly * 16 + lx];
              for (let kk = 0; kk < 16; kk++) {
                s += tileA[ly * 16 + kk] * tileW[kk * 16 + lx];
              }
              acc[ly * 16 + lx] = s;
            }
          }
        }
        for (let ly = 0; ly < 16; ly++) {
          const row = wy * 16 + ly;
          if (row >= M) continue;
          for (let lx = 0; lx < 16; lx++) {
            const col = wx * 16 + lx;
            if (col >= nDim) continue;
            let v = acc[ly * 16 + lx] + Bias[col];
            if (hasRes) v += Res[row * nDim + col];
            if (doRelu && v < 0) v = 0;
            Y[row * nDim + col] = v;
          }
        }
      }
    }
    return Y;
  }

  function convOp(layer, norm, src, res, doRelu) {
    const folded = v3.foldLayerF64(layer, norm);
    const gpuW = v3.packConvGpu(folded.weight, layer.outChannels, layer.inChannels, layer.kernel);
    const kDim = layer.inChannels * layer.kernel * layer.kernel;
    const A = layer.kernel === 3 ? im2col3x3(src, layer.inChannels) : src;
    return sgemmFused(A, gpuW, folded.bias, res, kDim, layer.outChannels, !!res, doRelu);
  }

  let trunk = convOp(model.stemConv, model.stemNorm, inputsHwc, null, true);
  for (const blk of model.blocks) {
    const h = convOp(blk.conv1, blk.norm1, trunk, null, true);
    trunk = convOp(blk.conv2, blk.norm2, h, trunk, true);
  }
  const polHwc = convOp(model.policyConv, model.policyNorm, trunk, null, true);
  const valHwc = convOp(model.valueConv, model.valueNorm, trunk, null, true);
  const out = [];
  for (let i = 0; i < batchCount; i++) {
    out.push(v3.forwardHeadsFromConvOutputs(model, polHwc, valHwc, i));
  }
  return out;
}

function checkWgslStatic(code, name) {
  let brace = 0, paren = 0;
  for (const ch of code) {
    if (ch === "{") brace++;
    else if (ch === "}") brace--;
    else if (ch === "(") paren++;
    else if (ch === ")") paren--;
    assert(brace >= 0 && paren >= 0, `${name}: unbalanced delimiters`);
  }
  assert.strictEqual(brace, 0, `${name}: unclosed brace`);
  assert.strictEqual(paren, 0, `${name}: unclosed paren`);
  assert(code.includes("@compute @workgroup_size("), `${name}: missing compute entrypoint`);
  assert(code.includes("fn main("), `${name}: missing main()`);
}

async function main() {
  // 1. Check IEEE-754 float16 decoder edge cases
  assert.strictEqual(v3.f16ToF32(0x0000), 0);
  assert.strictEqual(Object.is(v3.f16ToF32(0x8000), -0), true);
  assert.strictEqual(v3.f16ToF32(0x3c00), 1.0);
  assert.strictEqual(v3.f16ToF32(0xbc00), -1.0);
  assert.strictEqual(v3.f16ToF32(0x4000), 2.0);
  assert.strictEqual(v3.f16ToF32(0x0001), Math.pow(2, -24));
  assert.strictEqual(v3.f16ToF32(0x7c00), Infinity);
  assert.ok(Number.isNaN(v3.f16ToF32(0x7e00)));
  console.log("[PASS] IEEE-754 f16ToF32 decoder");

  // 2. Check WGSL shader syntax & binding consistency
  checkWgslStatic(v3.WGSL_IM2COL, "WGSL_IM2COL");
  checkWgslStatic(v3.WGSL_SGEMM, "WGSL_SGEMM");
  for (let b = 0; b <= 3; b++) assert(v3.WGSL_IM2COL.includes(`@binding(${b})`), `im2col binding ${b}`);
  for (let b = 0; b <= 6; b++) assert(v3.WGSL_SGEMM.includes(`@binding(${b})`), `sgemm binding ${b}`);
  console.log("[PASS] WGSL shader delimiters & binding layout");

  // 3. Parse XQPVRN01 (k1000-best80) and verify bit-level parity vs v2 engine
  const v1Path = path.join(ROOT, "public/k1000-best80-19ea8c34.net");
  const v1Buf = fs.readFileSync(v1Path);
  const m1v3 = v3.parseModel(toArrayBuffer(v1Buf));
  const m1v2 = v2.parseModel(toArrayBuffer(v1Buf));
  const board = new Int8Array(225);
  board[112] = 1; board[113] = -1; board[97] = 1; board[98] = -1;
  const r1v3 = v3.forward(m1v3, board, 1, 98);
  const r1v2 = v2.forward(m1v2, board, 1, 98);
  let maxV1Diff = Math.abs(r1v3.value - r1v2.value);
  for (let i = 0; i < 225; i++) maxV1Diff = Math.max(maxV1Diff, Math.abs(r1v3.policyLogits[i] - r1v2.policyLogits[i]));
  assert(maxV1Diff < 1e-6, `XQPVRN01 parity diff=${maxV1Diff}`);
  console.log(`[PASS] XQPVRN01 CPU parity vs v2 (max_diff=${maxV1Diff.toExponential(2)})`);

  // 4. Parse XQPVRN02 (128x12 FP16) & test CPU forward + WGSL mirror batch=3 vs PyTorch fixture
  const fixture = JSON.parse(fs.readFileSync("/tmp/p2b_i30_ref64.json", "utf8"));
  const v2Buf = fs.readFileSync(fixture.fp16_path);
  const m2 = v3.parseModel(toArrayBuffer(v2Buf));
  assert.strictEqual(m2.config.format, "XQPVRN02");
  assert.strictEqual(m2.config.trunkChannels, 128);
  assert.strictEqual(m2.config.residualBlocks, 12);

  let maxRawLogitDiff = 0, maxRawValDiff = 0, maxFusedLogitDiff = 0, maxFusedValDiff = 0;
  let top1Match = 0;
  for (const c of fixture.cases) {
    const bd = Int8Array.from(c.board);
    const out = v3.forward(m2, bd, c.currentPlayer, c.lastAction);
    let bestJs = 0, bestRaw = 0;
    for (let i = 0; i < 225; i++) {
      if (out.policyLogits[i] > out.policyLogits[bestJs]) bestJs = i;
      if (c.rawLogits[i] > c.rawLogits[bestRaw]) bestRaw = i;
      maxRawLogitDiff = Math.max(maxRawLogitDiff, Math.abs(out.policyLogits[i] - c.rawLogits[i]));
      maxFusedLogitDiff = Math.max(maxFusedLogitDiff, Math.abs(out.policyLogits[i] - c.fusedFp16Logits[i]));
    }
    if (bestJs === bestRaw) top1Match++;
    maxRawValDiff = Math.max(maxRawValDiff, Math.abs(out.value - c.rawValue));
    maxFusedValDiff = Math.max(maxFusedValDiff, Math.abs(out.value - c.fusedFp16Value));
  }
  assert(maxFusedLogitDiff < 5e-4 && maxFusedValDiff < 1e-4, `fused parity diff too big: ${maxFusedLogitDiff}, ${maxFusedValDiff}`);
  assert(maxRawLogitDiff <= 0.06 && maxRawValDiff <= 2e-3 && top1Match === fixture.cases.length,
    `raw FP16 parity out of bound: ${maxRawLogitDiff}, ${maxRawValDiff}, top1=${top1Match}`);
  console.log(`[PASS] XQPVRN02 JS forward parity (vs fused: dlogit=${maxFusedLogitDiff.toExponential(2)}, dval=${maxFusedValDiff.toExponential(2)}; vs raw FP32: dlogit=${maxRawLogitDiff.toFixed(4)}, top1=${top1Match}/8)`);

  // WGSL im2col + tiled 16x16 sgemm mirror batch B=3
  const B = 3;
  const batchInputs = new Float32Array(B * 225 * 4);
  for (let i = 0; i < B; i++) {
    const c = fixture.cases[i];
    v3.encodeBoard(Int8Array.from(c.board), c.currentPlayer, c.lastAction, batchInputs, i * 225 * 4);
  }
  const wgslOut = runWgslMirrorBatch(m2, batchInputs, B);
  let maxWgslLogit = 0, maxWgslVal = 0;
  for (let b = 0; b < B; b++) {
    const ref = fixture.cases[b];
    for (let i = 0; i < 225; i++) {
      maxWgslLogit = Math.max(maxWgslLogit, Math.abs(wgslOut[b].policyLogits[i] - ref.fusedFp16Logits[i]));
    }
    maxWgslVal = Math.max(maxWgslVal, Math.abs(wgslOut[b].value - ref.fusedFp16Value));
  }
  assert(maxWgslLogit < 5e-4 && maxWgslVal < 1e-4, `WGSL mirror diff: ${maxWgslLogit}, ${maxWgslVal}`);
  console.log(`[PASS] WGSL im2col+sgemm tiled(16x16) B=3 mirror parity (dlogit=${maxWgslLogit.toExponential(2)}, dval=${maxWgslVal.toExponential(2)})`);

  // 5. Mock WebGPU batched MCTS search (sims=48, leafBatch=1,4,8, reuse, cancel)
  let evalCalls = 0;
  m1v3.gpuRunner = {
    backend: "webgpu",
    maxBatch: 16,
    async evalBatch(states) {
      evalCalls++;
      return states.map((st) => v3.forward(m1v3, st.board, st.currentPlayer, st.lastAction));
    },
  };
  for (const lb of [1, 4, 8]) {
    evalCalls = 0;
    const st = v3.createState(board, 1, 98);
    const res = await v3.search(m1v3, st, { simulations: 48, leafBatch: lb, cPuct: 0.8, fpu: 0 });
    assert.strictEqual(res.backend, "webgpu");
    assert(res.action >= 0 && res.board !== 0);
    assert.strictEqual(res.root.n, 48, `root.n expected 48 for leafBatch=${lb}, got ${res.root.n}`);
    assert(evalCalls <= (lb === 8 ? 16 : 50), `too many evalCalls=${evalCalls} for leafBatch=${lb}`);
    console.log(`[PASS] GPU batched MCTS (leafBatch=${lb}, root.n=${res.root.n}, evalCalls=${evalCalls}, action=${res.action})`);
  }

  // Tree reuse & cancellation
  const session = new v3.SearchSession({ maxNodes: 12000, maxEdges: 250000 });
  const st0 = v3.createState(board, 1, 98);
  const r0 = await v3.search(m1v3, st0, { simulations: 24, leafBatch: 8, session });
  assert.strictEqual(r0.reused, false);
  const st1 = v3.createState(board, 1, 98);
  v3.applyMove(st1, r0.action);
  session.advance(r0.action);
  const oppMove = v3.candidateActions(st1.board, st1.moveCount)[0];
  v3.applyMove(st1, oppMove);
  session.advance(oppMove);
  const r1 = await v3.search(m1v3, st1, { simulations: 24, leafBatch: 8, session });
  assert.strictEqual(r1.reused, true);
  assert(r1.root.n === r1.inheritedVisits + 24);
  let stopNow = true;
  const rCancel = await v3.search(m1v3, st1, { simulations: 24, leafBatch: 8, session, shouldStop: () => stopNow });
  assert.strictEqual(rCancel.cancelled, true);
  console.log(`[PASS] GPU SearchSession reuse (inherited=${r1.inheritedVisits}, root.n=${r1.root.n}) & cancel`);

  // Check global isolation: v2 API still intact if present
  assert(typeof global.AlphaZeroGomokuV3.load === "function");
  const digest = crypto.createHash("sha256").update(fs.readFileSync(path.join(__dirname, "alphazero-gomoku-v3.src.js"))).digest("hex");
  console.log(`ALL_V3_TESTS_PASSED src_sha256=${digest}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
