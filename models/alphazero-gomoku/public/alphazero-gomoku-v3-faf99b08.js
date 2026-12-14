(function (global) {
  "use strict";

  const SIZE = 15;
  const CELLS = SIZE * SIZE;
  const PLANES = 4;

  function assert(condition, message) {
    if (!condition) throw new Error(message);
  }

  // ---------- IEEE-754 float16 -> float32 bit-exact converter ----------
  const _f16Scratch = new ArrayBuffer(4);
  const _u32View = new Uint32Array(_f16Scratch);
  const _f32View = new Float32Array(_f16Scratch);

  function f16ToF32(h) {
    const s = (h & 0x8000) << 16;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      if (f === 0) {
        _u32View[0] = s;
        return _f32View[0];
      }
      let m = f;
      let exp = 113; // 127 - 14
      while ((m & 0x0400) === 0) {
        m <<= 1;
        exp--;
      }
      _u32View[0] = s | (exp << 23) | ((m & 0x03ff) << 13);
      return _f32View[0];
    }
    if (e === 31) {
      _u32View[0] = s | 0x7f800000 | (f << 13);
      return _f32View[0];
    }
    _u32View[0] = s | ((e + 112) << 23) | (f << 13);
    return _f32View[0];
  }

  // ---------- Binary reader & XQPVRN01 / XQPVRN02 parsers ----------
  class BinaryReader {
    constructor(buffer) {
      this.buffer = buffer;
      this.view = new DataView(buffer);
      this.offset = 0;
    }
    bytes(count) {
      const out = new Uint8Array(this.buffer, this.offset, count);
      this.offset += count;
      return out;
    }
    u32() {
      const value = this.view.getUint32(this.offset, true);
      this.offset += 4;
      return value;
    }
    i32() {
      const value = this.view.getInt32(this.offset, true);
      this.offset += 4;
      return value;
    }
    f32() {
      const value = this.view.getFloat32(this.offset, true);
      this.offset += 4;
      return value;
    }
    _readCount(expected) {
      const low = this.view.getUint32(this.offset, true);
      const high = this.view.getUint32(this.offset + 4, true);
      this.offset += 8;
      const count = high * 4294967296 + low;
      assert(count === expected, `vector size mismatch: expected ${expected}, got ${count}`);
      return count;
    }
    vector(expected) {
      this._readCount(expected);
      const copy = new Float32Array(expected);
      if (this.offset % 4 === 0) {
        copy.set(new Float32Array(this.buffer, this.offset, expected));
      } else {
        for (let i = 0; i < expected; i++) copy[i] = this.view.getFloat32(this.offset + i * 4, true);
      }
      this.offset += expected * 4;
      return copy;
    }
    vectorF16(expected) {
      this._readCount(expected);
      const out = new Float32Array(expected);
      for (let i = 0; i < expected; i++) {
        out[i] = f16ToF32(this.view.getUint16(this.offset + i * 2, true));
      }
      this.offset += expected * 2;
      return out;
    }
  }

  // CPU layout: k = (ic * K + kr) * K + kc, packed[k * C_out + oc]
  function packConv(weight, outChannels, inChannels, kernel) {
    const kernelSize = inChannels * kernel * kernel;
    const packed = new Float32Array(kernelSize * outChannels);
    for (let out = 0; out < outChannels; out++) {
      const sourceBase = out * kernelSize;
      for (let k = 0; k < kernelSize; k++) {
        packed[k * outChannels + out] = weight[sourceBase + k];
      }
    }
    return packed;
  }

  // GPU layout for im2col(tap = kr * K + kc, k = tap * C_in + ic): W[k * C_out + oc]
  function packConvGpu(weight, outChannels, inChannels, kernel) {
    const kk = kernel * kernel;
    const kDim = inChannels * kk;
    const packed = new Float32Array(kDim * outChannels);
    for (let oc = 0; oc < outChannels; oc++) {
      const srcOc = oc * kDim;
      for (let ic = 0; ic < inChannels; ic++) {
        const srcIc = srcOc + ic * kk;
        for (let tap = 0; tap < kk; tap++) {
          const k = tap * inChannels + ic;
          packed[k * outChannels + oc] = weight[srcIc + tap];
        }
      }
    }
    return packed;
  }

  function readConvV1(reader, inChannels, outChannels, kernel, padding) {
    const weight = reader.vector(outChannels * inChannels * kernel * kernel);
    const bias = reader.vector(outChannels);
    return {
      inChannels, outChannels, kernel, padding,
      weight,
      packed: packConv(weight, outChannels, inChannels, kernel),
      bias,
    };
  }

  function readNormV1(reader, channels, epsilon) {
    const gamma = reader.vector(channels);
    const beta = reader.vector(channels);
    const mean = reader.vector(channels);
    const variance = reader.vector(channels);
    const scale = new Float32Array(channels);
    const bias = new Float32Array(channels);
    for (let c = 0; c < channels; c++) {
      scale[c] = gamma[c] / Math.sqrt(variance[c] + epsilon);
      bias[c] = beta[c] - mean[c] * scale[c];
    }
    return { gamma, beta, mean, variance, scale, bias };
  }

  function readLinear(reader, inputDim, outputDim, isF16) {
    const weight = isF16
      ? reader.vectorF16(inputDim * outputDim)
      : reader.vector(inputDim * outputDim);
    const bias = reader.vector(outputDim);
    return { inputDim, outputDim, weight, bias };
  }

  function readFusedConvV2(reader, inChannels, outChannels, kernel, padding) {
    const weight = reader.vectorF16(outChannels * inChannels * kernel * kernel);
    const bias = reader.vector(outChannels);
    return {
      conv: {
        inChannels, outChannels, kernel, padding,
        weight,
        packed: null, // populated lazily only if CPU forward runs
        bias: new Float32Array(outChannels),
      },
      norm: { scale: null, bias, folded: true },
    };
  }

  function ensurePackedCpu(layer) {
    if (!layer.packed) {
      layer.packed = packConv(layer.weight, layer.outChannels, layer.inChannels, layer.kernel);
    }
  }

  function parseModel(buffer) {
    const reader = new BinaryReader(buffer);
    const magic = String.fromCharCode(...reader.bytes(8));
    assert(magic === "XQPVRN01" || magic === "XQPVRN02", `invalid model magic: ${magic}`);
    const version = reader.u32();
    const isV2 = magic === "XQPVRN02";
    assert(isV2 ? version === 2 : version === 1, `unsupported model version ${version} for ${magic}`);

    const config = {
      format: magic,
      version,
      inputChannels: reader.i32(),
      height: reader.i32(),
      width: reader.i32(),
      trunkChannels: reader.i32(),
      residualBlocks: reader.i32(),
      policyChannels: reader.i32(),
      policySize: reader.i32(),
      valueChannels: reader.i32(),
      valueHidden: reader.i32(),
      threadNum: reader.i32(),
      seed: reader.i32(),
      epsilon: reader.f32(),
      momentum: reader.f32(),
    };
    assert(config.inputChannels === PLANES && config.height === SIZE && config.width === SIZE,
      "model board/input shape mismatch");
    assert(config.policySize === CELLS, "model policy size mismatch");

    const model = { config, blocks: [], backend: "cpu" };
    if (!isV2) {
      model.stemConv = readConvV1(reader, config.inputChannels, config.trunkChannels, 3, 1);
      model.stemNorm = readNormV1(reader, config.trunkChannels, config.epsilon);
      for (let i = 0; i < config.residualBlocks; i++) {
        model.blocks.push({
          conv1: readConvV1(reader, config.trunkChannels, config.trunkChannels, 3, 1),
          norm1: readNormV1(reader, config.trunkChannels, config.epsilon),
          conv2: readConvV1(reader, config.trunkChannels, config.trunkChannels, 3, 1),
          norm2: readNormV1(reader, config.trunkChannels, config.epsilon),
        });
      }
      model.policyConv = readConvV1(reader, config.trunkChannels, config.policyChannels, 1, 0);
      model.policyNorm = readNormV1(reader, config.policyChannels, config.epsilon);
      model.policyLinear = readLinear(reader, config.policyChannels * CELLS, config.policySize, false);
      model.valueConv = readConvV1(reader, config.trunkChannels, config.valueChannels, 1, 0);
      model.valueNorm = readNormV1(reader, config.valueChannels, config.epsilon);
      model.valueHidden = readLinear(reader, config.valueChannels * CELLS, config.valueHidden, false);
      model.valueOutput = readLinear(reader, config.valueHidden, 1, false);
    } else {
      const stem = readFusedConvV2(reader, config.inputChannels, config.trunkChannels, 3, 1);
      model.stemConv = stem.conv;
      model.stemNorm = stem.norm;
      for (let i = 0; i < config.residualBlocks; i++) {
        const b1 = readFusedConvV2(reader, config.trunkChannels, config.trunkChannels, 3, 1);
        const b2 = readFusedConvV2(reader, config.trunkChannels, config.trunkChannels, 3, 1);
        model.blocks.push({ conv1: b1.conv, norm1: b1.norm, conv2: b2.conv, norm2: b2.norm });
      }
      const pConv = readFusedConvV2(reader, config.trunkChannels, config.policyChannels, 1, 0);
      model.policyConv = pConv.conv;
      model.policyNorm = pConv.norm;
      model.policyLinear = readLinear(reader, config.policyChannels * CELLS, config.policySize, true);
      const vConv = readFusedConvV2(reader, config.trunkChannels, config.valueChannels, 1, 0);
      model.valueConv = vConv.conv;
      model.valueNorm = vConv.norm;
      model.valueHidden = readLinear(reader, config.valueChannels * CELLS, config.valueHidden, true);
      model.valueOutput = readLinear(reader, config.valueHidden, 1, true);
    }
    assert(reader.offset === buffer.byteLength,
      `trailing model bytes: ${buffer.byteLength - reader.offset}`);
    return model;
  }

  // ---------- CPU reference forward ----------
  function convAffine(input, H, W, layer, norm, relu) {
    ensurePackedCpu(layer);
    const C_in = layer.inChannels, C_out = layer.outChannels;
    const K = layer.kernel, pad = layer.padding;
    const packed = layer.packed, bias = norm.bias;
    const out = new Float32Array(H * W * C_out);

    const r0 = pad, r1 = H - pad, c0 = pad, c1 = W - pad;
    for (let r = 0; r < H; r++) {
      const rowMid = r >= r0 && r < r1;
      for (let c = 0; c < W; c++) {
        const ob = (r * W + c) * C_out;
        for (let oc = 0; oc < C_out; oc++) out[ob + oc] = bias[oc];

        if (rowMid && c >= c0 && c < c1) {
          const iCol = ((r - pad) * W + (c - pad)) * C_in;
          for (let ic = 0; ic < C_in; ic++) {
            let wb = ic * K * K * C_out;
            for (let kr = 0; kr < K; kr++) {
              const iRow = iCol + kr * W * C_in;
              for (let kc = 0; kc < K; kc++, wb += C_out) {
                const v = input[iRow + kc * C_in + ic];
                let oc = 0;
                for (; oc + 3 < C_out; oc += 4) {
                  out[ob + oc]     += v * packed[wb + oc];
                  out[ob + oc + 1] += v * packed[wb + oc + 1];
                  out[ob + oc + 2] += v * packed[wb + oc + 2];
                  out[ob + oc + 3] += v * packed[wb + oc + 3];
                }
                for (; oc < C_out; oc++) out[ob + oc] += v * packed[wb + oc];
              }
            }
          }
        } else {
          let kp = 0;
          for (let ic = 0; ic < C_in; ic++) {
            for (let kr = 0; kr < K; kr++) {
              const ir = r + kr - pad;
              for (let kc = 0; kc < K; kc++, kp++) {
                const jc = c + kc - pad;
                if (ir < 0 || ir >= H || jc < 0 || jc >= W) continue;
                const v = input[(ir * W + jc) * C_in + ic];
                const wb = kp * C_out;
                for (let oc = 0; oc < C_out; oc++) out[ob + oc] += v * packed[wb + oc];
              }
            }
          }
        }
        if (relu) for (let oc = 0; oc < C_out; oc++) { const x = out[ob + oc]; if (x < 0) out[ob + oc] = 0; }
      }
    }
    return out;
  }

  function residualForward(input, config, block) {
    const first = convAffine(input, config.height, config.width, block.conv1, block.norm1, true);
    const second = convAffine(first, config.height, config.width, block.conv2, block.norm2, false);
    const out = new Float32Array(input.length);
    for (let i = 0; i < input.length; i++) out[i] = Math.max(0, input[i] + second[i]);
    return out;
  }

  function flattenNCHW(nhwc, channels) {
    const flat = new Float32Array(CELLS * channels);
    for (let channel = 0; channel < channels; channel++) {
      for (let pos = 0; pos < CELLS; pos++) flat[channel * CELLS + pos] = nhwc[pos * channels + channel];
    }
    return flat;
  }

  function linear(input, layer, relu) {
    const out = new Float32Array(layer.outputDim);
    for (let output = 0; output < layer.outputDim; output++) {
      let sum = layer.bias[output];
      const base = output * layer.inputDim;
      for (let inputIndex = 0; inputIndex < layer.inputDim; inputIndex++) {
        sum += input[inputIndex] * layer.weight[base + inputIndex];
      }
      out[output] = relu && sum < 0 ? 0 : sum;
    }
    return out;
  }

  function encodeBoard(board, currentPlayer, lastAction, dst, dstOffset) {
    const out = dst || new Float32Array(CELLS * PLANES);
    const off = dstOffset || 0;
    const isBlack = currentPlayer === 1 ? 1 : 0;
    for (let pos = 0; pos < CELLS; pos++) {
      const s = board[pos];
      const base = off + pos * PLANES;
      out[base] = s === currentPlayer ? 1 : 0;
      out[base + 1] = s === -currentPlayer ? 1 : 0;
      out[base + 2] = pos === lastAction ? 1 : 0;
      out[base + 3] = isBlack;
    }
    return out;
  }

  function foldConvBnForCpu(model) {
    if (model._foldedCpu) return;
    const foldPair = (layer, norm) => {
      if (norm.folded) return;
      const C_in = layer.inChannels, C_out = layer.outChannels, kernelSize = C_in * layer.kernel * layer.kernel;
      for (let k = 0; k < kernelSize; k++) {
        const wb = k * C_out;
        for (let oc = 0; oc < C_out; oc++) layer.packed[wb + oc] *= norm.scale[oc];
      }
      norm.folded = true;
    };
    foldPair(model.stemConv, model.stemNorm);
    for (const block of model.blocks) {
      foldPair(block.conv1, block.norm1);
      foldPair(block.conv2, block.norm2);
    }
    foldPair(model.policyConv, model.policyNorm);
    foldPair(model.valueConv, model.valueNorm);
    model._foldedCpu = true;
  }

  function foldLayerF64(layer, norm) {
    if (norm.folded) return { weight: layer.weight, bias: norm.bias };
    const outCh = layer.outChannels;
    const kSize = layer.inChannels * layer.kernel * layer.kernel;
    const weight = new Float32Array(layer.weight.length);
    for (let oc = 0; oc < outCh; oc++) {
      const sc = norm.scale[oc];
      const base = oc * kSize;
      for (let k = 0; k < kSize; k++) weight[base + k] = layer.weight[base + k] * sc;
    }
    return { weight, bias: norm.bias };
  }

  function forwardHeadsFromConvOutputs(model, polConvHwc, valConvHwc, bIdx) {
    const pCh = model.config.policyChannels;
    const vCh = model.config.valueChannels;
    const pFlat = flattenNCHW(
      polConvHwc.subarray(bIdx * CELLS * pCh, (bIdx + 1) * CELLS * pCh), pCh);
    const vFlat = flattenNCHW(
      valConvHwc.subarray(bIdx * CELLS * vCh, (bIdx + 1) * CELLS * vCh), vCh);
    const policyLogits = linear(pFlat, model.policyLinear, false);
    const hidden = linear(vFlat, model.valueHidden, true);
    const value = Math.tanh(linear(hidden, model.valueOutput, false)[0]);
    return { policyLogits, value };
  }

  function forward(model, board, currentPlayer, lastAction) {
    foldConvBnForCpu(model);
    let x = convAffine(encodeBoard(board, currentPlayer, lastAction),
      model.config.height, model.config.width, model.stemConv, model.stemNorm, true);
    for (const block of model.blocks) x = residualForward(x, model.config, block);
    const policyConv = convAffine(x, model.config.height, model.config.width, model.policyConv, model.policyNorm, true);
    const valueConv = convAffine(x, model.config.height, model.config.width, model.valueConv, model.valueNorm, true);
    return forwardHeadsFromConvOutputs(model, policyConv, valueConv, 0);
  }

  // ---------- Native WebGPU (WGSL) compute engine ----------
  const WGSL_IM2COL = `
struct BatchParams {
  m: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
struct LayerParams {
  cin: u32,
  cout: u32,
  has_res: u32,
  do_relu: u32,
};
@group(0) @binding(0) var<uniform> bp: BatchParams;
@group(0) @binding(1) var<uniform> lp: LayerParams;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> col: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let k_dim = 9u * lp.cin;
  let total = bp.m * k_dim;
  if (idx >= total) { return; }
  let row = idx / k_dim;
  let k = idx - row * k_dim;
  let b = row / 225u;
  let pos = row - b * 225u;
  let r = i32(pos / 15u);
  let c = i32(pos - u32(r) * 15u);
  let tap = k / lp.cin;
  let ic = k - tap * lp.cin;
  let kr = i32(tap / 3u);
  let kc = i32(tap - u32(kr) * 3u);
  let ir = r + kr - 1;
  let jc = c + kc - 1;
  var val: f32 = 0.0;
  if (ir >= 0 && ir < 15 && jc >= 0 && jc < 15) {
    let src_row = b * 225u + u32(ir) * 15u + u32(jc);
    val = src[src_row * lp.cin + ic];
  }
  col[idx] = val;
}
`;

  const WGSL_SGEMM = `
struct BatchParams {
  m: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
struct SgemmParams {
  k_dim: u32,
  n_dim: u32,
  has_res: u32,
  do_relu: u32,
};
@group(0) @binding(0) var<uniform> bp: BatchParams;
@group(0) @binding(1) var<uniform> sp: SgemmParams;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> Bias: array<f32>;
@group(0) @binding(5) var<storage, read> Res: array<f32>;
@group(0) @binding(6) var<storage, read_write> Y: array<f32>;

var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileW: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.y * 16u + lid.y;
  let col = wid.x * 16u + lid.x;
  var acc: f32 = 0.0;
  let numTiles = (sp.k_dim + 15u) / 16u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let kA = t * 16u + lid.x;
    let kW = t * 16u + lid.y;
    if (row < bp.m && kA < sp.k_dim) {
      tileA[lid.y][lid.x] = A[row * sp.k_dim + kA];
    } else {
      tileA[lid.y][lid.x] = 0.0;
    }
    if (kW < sp.k_dim && col < sp.n_dim) {
      tileW[lid.y][lid.x] = W[kW * sp.n_dim + col];
    } else {
      tileW[lid.y][lid.x] = 0.0;
    }
    workgroupBarrier();
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      acc = fma(tileA[lid.y][kk], tileW[kk][lid.x], acc);
    }
    workgroupBarrier();
  }
  if (row < bp.m && col < sp.n_dim) {
    acc = acc + Bias[col];
    if (sp.has_res != 0u) {
      acc = acc + Res[row * sp.n_dim + col];
    }
    if (sp.do_relu != 0u) {
      acc = max(acc, 0.0);
    }
    Y[row * sp.n_dim + col] = acc;
  }
}
`;

  async function createWebGpuRunner(model, options = {}) {
    assert(typeof navigator !== "undefined" && navigator.gpu, "WebGPU not supported");
    const adapter = await navigator.gpu.requestAdapter(
      options.powerPreference ? { powerPreference: options.powerPreference } : { powerPreference: "high-performance" }
    );
    assert(adapter, "WebGPU adapter unavailable");
    const device = await adapter.requestDevice();

    let destroyed = false;
    device.lost.then((info) => {
      destroyed = true;
      if (options.onDeviceLost) options.onDeviceLost(info);
    });

    const maxBatch = Math.max(1, options.maxBatch || 16);
    const trunk = model.config.trunkChannels;
    const pCh = model.config.policyChannels;
    const vCh = model.config.valueChannels;
    const U_STORAGE = global.GPUBufferUsage.STORAGE;
    const U_UNIFORM = global.GPUBufferUsage.UNIFORM;
    const U_COPY_DST = global.GPUBufferUsage.COPY_DST;
    const U_COPY_SRC = global.GPUBufferUsage.COPY_SRC;
    const U_MAP_READ = global.GPUBufferUsage.MAP_READ;
    const allocatedBuffers = [];

    const makeBuf = (size, usage) => {
      const b = device.createBuffer({ size: Math.max(16, (size + 3) & ~3), usage });
      allocatedBuffers.push(b);
      return b;
    };
    const uploadBuf = (typedArr, extraUsage) => {
      const byteLen = Math.max(16, (typedArr.byteLength + 3) & ~3);
      const b = makeBuf(byteLen, extraUsage | U_COPY_DST);
      device.queue.writeBuffer(b, 0, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
      return b;
    };
    const makeU32Uniform = (a, b, c, d) => uploadBuf(new Uint32Array([a >>> 0, b >>> 0, c >>> 0, d >>> 0]), U_UNIFORM);

    // Activation ping-pong buffers (strictly disjoint per dispatch)
    const trunkBytes = maxBatch * CELLS * trunk * 4;
    const buf0 = makeBuf(trunkBytes, U_STORAGE | U_COPY_DST);
    const buf1 = makeBuf(trunkBytes, U_STORAGE);
    const buf2 = makeBuf(trunkBytes, U_STORAGE);
    const bufCol = makeBuf(maxBatch * CELLS * Math.max(PLANES, trunk) * 9 * 4, U_STORAGE);
    const polBytes = maxBatch * CELLS * pCh * 4;
    const valBytes = maxBatch * CELLS * vCh * 4;
    const bufPol = makeBuf(polBytes, U_STORAGE | U_COPY_SRC);
    const bufVal = makeBuf(valBytes, U_STORAGE | U_COPY_SRC);
    const readPol = makeBuf(polBytes, U_MAP_READ | U_COPY_DST);
    const readVal = makeBuf(valBytes, U_MAP_READ | U_COPY_DST);
    const bufDummyRes = makeBuf(16, U_STORAGE);
    const batchUniform = makeBuf(16, U_UNIFORM | U_COPY_DST);

    const im2colLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 2, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });
    const sgemmLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 2, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 5, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 6, visibility: global.GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });

    const im2colPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [im2colLayout] }),
      compute: { module: device.createShaderModule({ code: WGSL_IM2COL }), entryPoint: "main" },
    });
    const sgemmPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [sgemmLayout] }),
      compute: { module: device.createShaderModule({ code: WGSL_SGEMM }), entryPoint: "main" },
    });

    const ops = [];
    const addConvOp = (layer, norm, srcBuf, resBuf, dstBuf, doRelu) => {
      const folded = foldLayerF64(layer, norm);
      const gpuW = packConvGpu(folded.weight, layer.outChannels, layer.inChannels, layer.kernel);
      const wBuf = uploadBuf(gpuW, U_STORAGE);
      const bBuf = uploadBuf(folded.bias, U_STORAGE);
      const kDim = layer.inChannels * layer.kernel * layer.kernel;
      const hasRes = resBuf ? 1 : 0;

      if (layer.kernel === 3) {
        const imBg = device.createBindGroup({
          layout: im2colLayout,
          entries: [
            { binding: 0, resource: { buffer: batchUniform } },
            { binding: 1, resource: { buffer: makeU32Uniform(layer.inChannels, layer.outChannels, 0, 0) } },
            { binding: 2, resource: { buffer: srcBuf } },
            { binding: 3, resource: { buffer: bufCol } },
          ],
        });
        const sgBg = device.createBindGroup({
          layout: sgemmLayout,
          entries: [
            { binding: 0, resource: { buffer: batchUniform } },
            { binding: 1, resource: { buffer: makeU32Uniform(kDim, layer.outChannels, hasRes, doRelu ? 1 : 0) } },
            { binding: 2, resource: { buffer: bufCol } },
            { binding: 3, resource: { buffer: wBuf } },
            { binding: 4, resource: { buffer: bBuf } },
            { binding: 5, resource: { buffer: resBuf || bufDummyRes } },
            { binding: 6, resource: { buffer: dstBuf } },
          ],
        });
        ops.push({ imBg, kDim, sgBg, nDim: layer.outChannels });
      } else {
        const sgBg = device.createBindGroup({
          layout: sgemmLayout,
          entries: [
            { binding: 0, resource: { buffer: batchUniform } },
            { binding: 1, resource: { buffer: makeU32Uniform(kDim, layer.outChannels, hasRes, doRelu ? 1 : 0) } },
            { binding: 2, resource: { buffer: srcBuf } },
            { binding: 3, resource: { buffer: wBuf } },
            { binding: 4, resource: { buffer: bBuf } },
            { binding: 5, resource: { buffer: resBuf || bufDummyRes } },
            { binding: 6, resource: { buffer: dstBuf } },
          ],
        });
        ops.push({ imBg: null, kDim, sgBg, nDim: layer.outChannels });
      }
    };

    // Build static DAG for stem -> residualBlocks -> policy/value 1x1 convs
    addConvOp(model.stemConv, model.stemNorm, buf0, null, buf1, true);
    let trunkBuf = buf1;
    let altBuf = buf2;
    for (const blk of model.blocks) {
      addConvOp(blk.conv1, blk.norm1, trunkBuf, null, buf0, true);
      addConvOp(blk.conv2, blk.norm2, buf0, trunkBuf, altBuf, true);
      const tmp = trunkBuf;
      trunkBuf = altBuf;
      altBuf = tmp;
    }
    addConvOp(model.policyConv, model.policyNorm, trunkBuf, null, bufPol, true);
    addConvOp(model.valueConv, model.valueNorm, trunkBuf, null, bufVal, true);

    const runChunk = async (inputs, count) => {
      assert(!destroyed, "WebGPU device lost or destroyed");
      const m = count * CELLS;
      const inBytes = m * PLANES * 4;
      device.queue.writeBuffer(buf0, 0, inputs.buffer, inputs.byteOffset, inBytes);
      device.queue.writeBuffer(batchUniform, 0, new Uint32Array([m, 0, 0, 0]));

      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const op of ops) {
        if (op.imBg) {
          pass.setPipeline(im2colPipeline);
          pass.setBindGroup(0, op.imBg);
          pass.dispatchWorkgroups(Math.ceil((m * op.kDim) / 256));
        }
        pass.setPipeline(sgemmPipeline);
        pass.setBindGroup(0, op.sgBg);
        pass.dispatchWorkgroups(Math.ceil(op.nDim / 16), Math.ceil(m / 16));
      }
      pass.end();

      const polOutBytes = count * CELLS * pCh * 4;
      const valOutBytes = count * CELLS * vCh * 4;
      encoder.copyBufferToBuffer(bufPol, 0, readPol, 0, polOutBytes);
      encoder.copyBufferToBuffer(bufVal, 0, readVal, 0, valOutBytes);
      device.queue.submit([encoder.finish()]);

      await Promise.all([
        readPol.mapAsync(global.GPUMapMode.READ, 0, polOutBytes),
        readVal.mapAsync(global.GPUMapMode.READ, 0, valOutBytes),
      ]);
      const polHwc = new Float32Array(readPol.getMappedRange(0, polOutBytes)).slice();
      const valHwc = new Float32Array(readVal.getMappedRange(0, valOutBytes)).slice();
      readPol.unmap();
      readVal.unmap();

      const out = new Array(count);
      for (let i = 0; i < count; i++) out[i] = forwardHeadsFromConvOutputs(model, polHwc, valHwc, i);
      return out;
    };

    let queueLock = Promise.resolve();
    const evalBatch = (states) => {
      const work = async () => {
        const n = states.length;
        if (n === 0) return [];
        const all = new Array(n);
        for (let off = 0; off < n; off += maxBatch) {
          const count = Math.min(maxBatch, n - off);
          const inputs = new Float32Array(count * CELLS * PLANES);
          for (let i = 0; i < count; i++) {
            const st = states[off + i];
            encodeBoard(st.board, st.currentPlayer, st.lastAction, inputs, i * CELLS * PLANES);
          }
          const chunkOut = await runChunk(inputs, count);
          for (let i = 0; i < count; i++) all[off + i] = chunkOut[i];
        }
        return all;
      };
      const next = queueLock.then(work, work);
      queueLock = next.catch(() => {});
      return next;
    };

    return {
      backend: "webgpu",
      maxBatch,
      adapterInfo: adapter.info || null,
      evalBatch,
      destroy() {
        if (destroyed) return;
        destroyed = true;
        for (const b of allocatedBuffers) {
          try { b.destroy(); } catch (_) {}
        }
        try { device.destroy(); } catch (_) {}
      },
    };
  }

  // ---------- Policy softmax & game rules ----------
  function legalSoftmax(logits, board) {
    let max = -Infinity;
    for (let i = 0; i < CELLS; i++) {
      if (board[i] === 0 && logits[i] > max) max = logits[i];
    }
    const probs = new Float32Array(CELLS);
    if (max === -Infinity) return probs;
    let sum = 0;
    for (let i = 0; i < CELLS; i++) {
      if (board[i] !== 0) continue;
      const e = Math.exp(logits[i] - max);
      probs[i] = e;
      sum += e;
    }
    if (sum > 0) for (let i = 0; i < CELLS; i++) probs[i] /= sum;
    return probs;
  }

  function candidateActions(board, moveCount) {
    if (moveCount === 0) return [((SIZE >> 1) * SIZE) + (SIZE >> 1)];
    const actions = [];
    for (let r = 0; r < SIZE; r++) {
      for (let c = 0; c < SIZE; c++) {
        const index = r * SIZE + c;
        if (board[index] !== 0) continue;
        let near = false;
        for (let dr = -2; dr <= 2 && !near; dr++) {
          const nr = r + dr;
          if (nr < 0 || nr >= SIZE) continue;
          for (let dc = -2; dc <= 2; dc++) {
            const nc = c + dc;
            if (nc < 0 || nc >= SIZE) continue;
            if (board[nr * SIZE + nc] !== 0) { near = true; break; }
          }
        }
        if (near) actions.push(index);
      }
    }
    return actions;
  }

  const DIRS = [[1, 0], [0, 1], [1, 1], [1, -1]];
  function checkWin(board, action, stone) {
    const r = (action / SIZE) | 0;
    const c = action % SIZE;
    for (const [dr, dc] of DIRS) {
      let count = 1;
      for (const s of [-1, 1]) {
        for (let k = 1; k < 5; k++) {
          const nr = r + s * k * dr;
          const nc = c + s * k * dc;
          if (nr < 0 || nr >= SIZE || nc < 0 || nc >= SIZE || board[nr * SIZE + nc] !== stone) break;
          count++;
        }
      }
      if (count >= 5) return true;
    }
    return false;
  }

  function applyMove(state, action) {
    if (state.board[action] !== 0 || state.result !== 0) return false;
    const stone = state.currentPlayer;
    state.board[action] = stone;
    state.lastAction = action;
    state.moveCount++;
    if (checkWin(state.board, action, stone)) state.result = stone;
    else if (state.moveCount >= CELLS) state.result = 2;
    else state.currentPlayer = -stone;
    return true;
  }

  function cloneState(state) {
    return {
      board: new Int8Array(state.board),
      currentPlayer: state.currentPlayer,
      moveCount: state.moveCount,
      lastAction: state.lastAction,
      result: state.result,
    };
  }

  function sameState(a, b) {
    if (!a || !b || a.currentPlayer !== b.currentPlayer ||
        a.moveCount !== b.moveCount || a.lastAction !== b.lastAction ||
        a.result !== b.result) return false;
    for (let i = 0; i < CELLS; i++) if (a.board[i] !== b.board[i]) return false;
    return true;
  }

  function newNode() {
    return { n: 0, w: 0, edges: null };
  }

  class SearchSession {
    constructor(options = {}) {
      this.maxNodes = Math.max(16, options.maxNodes || 12000);
      this.maxEdges = Math.max(256, options.maxEdges || 250000);
      this.reset();
    }
    reset() {
      this.root = null;
      this.rootState = null;
      this.nodeCount = 0;
      this.edgeCount = 0;
      this.epoch = 0;
      this.budgetExhausted = false;
    }
    allocateNode() {
      if (this.nodeCount >= this.maxNodes) { this.budgetExhausted = true; return null; }
      this.nodeCount++;
      return newNode();
    }
    reserveEdges(count) {
      if (this.edgeCount + count > this.maxEdges) { this.budgetExhausted = true; return false; }
      this.edgeCount += count;
      return true;
    }
    recountReachable() {
      if (!this.root) { this.nodeCount = 0; this.edgeCount = 0; return true; }
      let nodes = 0, edges = 0;
      const stack = [this.root];
      while (stack.length) {
        const cur = stack.pop();
        if (++nodes > this.maxNodes) { this.budgetExhausted = true; return false; }
        if (cur.edges) {
          edges += cur.edges.length;
          if (edges > this.maxEdges) { this.budgetExhausted = true; return false; }
          for (const e of cur.edges) if (e.child) stack.push(e.child);
        }
      }
      this.nodeCount = nodes;
      this.edgeCount = edges;
      return true;
    }
    begin(state) {
      let reused = false;
      if (!this.root || this.budgetExhausted || !sameState(this.rootState, state)) {
        this.reset();
        this.root = this.allocateNode();
        this.rootState = cloneState(state);
      } else {
        reused = true;
      }
      return { root: this.root, token: ++this.epoch, reused };
    }
    cancelled(token, shouldStop) {
      return token !== this.epoch || (shouldStop ? shouldStop() : false);
    }
    advance(action) {
      const exhausted = this.budgetExhausted;
      if (!this.root || !this.rootState || !applyMove(this.rootState, action)) { this.reset(); return false; }
      const edge = this.root.edges && this.root.edges.find((item) => item.action === action);
      if (!edge) { this.reset(); return false; }
      if (!edge.child) edge.child = this.allocateNode();
      if (!edge.child) { this.reset(); return false; }
      this.root = edge.child;
      this.epoch++;
      if (exhausted || !this.recountReachable()) { this.reset(); return false; }
      return true;
    }
    align(state) {
      if (sameState(this.rootState, state)) return true;
      if (!this.rootState || state.moveCount !== this.rootState.moveCount + 1 || state.lastAction < 0) return false;
      const next = cloneState(this.rootState);
      if (!applyMove(next, state.lastAction) || !sameState(next, state)) return false;
      return this.advance(state.lastAction);
    }
  }

  function expandWithPolicy(node, state, policy, session) {
    const actions = candidateActions(state.board, state.moveCount);
    if (session && !session.reserveEdges(actions.length)) return null;
    let sum = 0;
    for (const action of actions) sum += policy[action];
    node.edges = actions.map((action) => ({
      action,
      prior: sum > 0 ? policy[action] / sum : 0,
      n: 0,
      w: 0,
      child: null,
    }));
    return node.edges;
  }

  function terminalValue(state) {
    return state.result === 2 ? 0 : -1;
  }

  function backprop(path, leafValue, sign) {
    let value = leafValue;
    for (let i = path.length - 1; i >= 0; i--) {
      value = -value;
      const [parent, edge] = path[i];
      edge.n += sign;
      edge.w += sign * value;
      parent.n += sign;
      parent.w += sign * value;
    }
  }

  async function forwardAsync(model, board, currentPlayer, lastAction) {
    if (model && model.gpuRunner) {
      const [out] = await model.gpuRunner.evalBatch([{ board, currentPlayer, lastAction }]);
      return out;
    }
    return forward(model, board, currentPlayer, lastAction);
  }

  // Virtual-loss batched GPU MCTS search
  async function searchGpu(model, rootState, options = {}) {
    const simulations = Math.max(1, options.simulations || 48);
    const leafBatch = Math.max(1, Math.min(model.gpuRunner.maxBatch || 16, options.leafBatch || 8));
    const cPuct = options.cPuct == null ? 0.8 : options.cPuct;
    const fpu = options.fpu || 0;
    const session = options.session || null;
    if (session && !sameState(session.rootState, rootState)) session.align(rootState);
    const started = session ? session.begin(rootState) : { root: newNode(), token: 0, reused: false };
    const root = started.root;
    const inheritedVisits = root.n;
    const checkStop = () =>
      (session && session.cancelled(started.token, options.shouldStop)) ||
      (!session && options.shouldStop && options.shouldStop());

    let rootValue = null;
    if (root.edges == null) {
      const [ev] = await model.gpuRunner.evalBatch([rootState]);
      if (checkStop()) return { cancelled: true, action: -1, visits: [], root };
      rootValue = ev.value;
      const pol = legalSoftmax(ev.policyLogits, rootState.board);
      expandWithPolicy(root, rootState, pol, session);
    }

    let done = 0;
    while (done < simulations) {
      if (checkStop()) return { cancelled: true, action: -1, visits: [], root };
      if (session && session.budgetExhausted) break;

      const want = Math.min(leafBatch, simulations - done);
      const pending = [];
      const inFlight = new Set();

      for (let b = 0; b < want; b++) {
        if (session && session.budgetExhausted) break;
        const state = cloneState(rootState);
        let node = root;
        const path = [];
        let leafMode = "term", termVal = 0;
        while (true) {
          if (state.result !== 0) { termVal = terminalValue(state); leafMode = "term"; break; }
          if (node.edges == null) {
            if (inFlight.has(node)) { leafMode = "busy"; break; }
            leafMode = "eval"; break;
          }
          const parentQ = node.n > 0 ? node.w / node.n : 0;
          const sqrtN = Math.sqrt(Math.max(1, node.n));
          let best = node.edges[0], bestScore = -Infinity;
          for (const edge of node.edges) {
            const q = edge.n > 0 ? edge.w / edge.n : parentQ - fpu;
            const u = cPuct * edge.prior * sqrtN / (1 + edge.n);
            const score = q + u;
            if (score > bestScore) { bestScore = score; best = edge; }
          }
          path.push([node, best]);
          applyMove(state, best.action);
          if (best.child == null) {
            best.child = session ? session.allocateNode() : newNode();
            if (best.child == null) { termVal = 0; leafMode = "term"; break; }
          }
          node = best.child;
        }
        if (leafMode === "busy") break;
        if (leafMode === "term") {
          backprop(path, termVal, 1);
          done++;
        } else {
          backprop(path, -1, 1); // apply virtual loss
          inFlight.add(node);
          pending.push({ path, node, state });
        }
      }

      if (pending.length === 0) {
        if (want > 0 && !(session && session.budgetExhausted)) continue;
        break;
      }

      let evals;
      try {
        evals = await model.gpuRunner.evalBatch(pending.map((x) => x.state));
      } catch (err) {
        for (const item of pending) backprop(item.path, -1, -1);
        throw err;
      }
      if (checkStop()) {
        for (const item of pending) backprop(item.path, -1, -1);
        return { cancelled: true, action: -1, visits: [], root };
      }

      for (let i = 0; i < pending.length; i++) {
        const item = pending[i];
        backprop(item.path, -1, -1); // undo virtual loss
        const pol = legalSoftmax(evals[i].policyLogits, item.state.board);
        expandWithPolicy(item.node, item.state, pol, session);
        backprop(item.path, evals[i].value, 1);
        done++;
      }
    }

    assert(root.edges && root.edges.length, "search root has no candidate moves");
    let best = root.edges[0];
    for (const edge of root.edges) if (edge.n > best.n) best = edge;
    if (rootValue == null && root.n > 0) rootValue = Math.max(-1, Math.min(1, root.w / root.n));
    return {
      action: best.action,
      visits: root.edges.map((edge) => ({ action: edge.action, n: edge.n, q: edge.n ? edge.w / edge.n : 0, p: edge.prior })),
      root,
      rootValue,
      reused: started.reused,
      inheritedVisits,
      backend: "webgpu",
      nodeCount: session ? session.nodeCount : null,
      edgeCount: session ? session.edgeCount : null,
      budgetExhausted: session ? session.budgetExhausted : false,
    };
  }

  // CPU fallback MCTS (exact v2 behavior)
  async function searchCpu(model, rootState, options = {}) {
    const simulations = Math.max(1, options.simulations || 60);
    const cPuct = options.cPuct == null ? 1.5 : options.cPuct;
    const fpu = options.fpu || 0;
    const yieldEvery = Math.max(1, options.yieldEvery || 4);
    const session = options.session || null;
    if (session && !sameState(session.rootState, rootState)) session.align(rootState);
    const started = session ? session.begin(rootState) : { root: newNode(), token: 0, reused: false };
    const root = started.root;
    const inheritedVisits = root.n;
    const evalCpu = (st) => {
      const out = forward(model, st.board, st.currentPlayer, st.lastAction);
      return { policy: legalSoftmax(out.policyLogits, st.board), value: out.value };
    };
    let rootValue = null;
    if (root.edges == null) {
      const ev = evalCpu(cloneState(rootState));
      rootValue = ev.value;
      expandWithPolicy(root, rootState, ev.policy, session);
    }

    for (let sim = 0; sim < simulations; sim++) {
      if ((session && session.cancelled(started.token, options.shouldStop)) ||
          (!session && options.shouldStop && options.shouldStop())) {
        return { cancelled: true, action: -1, visits: [], root };
      }
      if (session && session.budgetExhausted) break;
      const state = cloneState(rootState);
      let node = root;
      const path = [];
      let leafValue;
      while (true) {
        if (state.result !== 0) { leafValue = terminalValue(state); break; }
        if (node.edges == null) {
          const ev = evalCpu(state);
          expandWithPolicy(node, state, ev.policy, session);
          leafValue = ev.value;
          break;
        }
        const parentQ = node.n > 0 ? node.w / node.n : 0;
        const sqrtN = Math.sqrt(Math.max(1, node.n));
        let best = node.edges[0], bestScore = -Infinity;
        for (const edge of node.edges) {
          const q = edge.n > 0 ? edge.w / edge.n : parentQ - fpu;
          const u = cPuct * edge.prior * sqrtN / (1 + edge.n);
          const score = q + u;
          if (score > bestScore) { bestScore = score; best = edge; }
        }
        path.push([node, best]);
        applyMove(state, best.action);
        if (best.child == null) {
          best.child = session ? session.allocateNode() : newNode();
          if (best.child == null) { leafValue = 0; break; }
        }
        node = best.child;
      }
      backprop(path, leafValue, 1);
      if ((sim + 1) % yieldEvery === 0) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if ((session && session.cancelled(started.token, options.shouldStop)) ||
            (!session && options.shouldStop && options.shouldStop())) {
          return { cancelled: true, action: -1, visits: [], root };
        }
      }
    }

    assert(root.edges && root.edges.length, "search root has no candidate moves");
    let best = root.edges[0];
    for (const edge of root.edges) if (edge.n > best.n) best = edge;
    if (rootValue == null && root.n > 0) rootValue = Math.max(-1, Math.min(1, root.w / root.n));
    return {
      action: best.action,
      visits: root.edges.map((edge) => ({ action: edge.action, n: edge.n, q: edge.n ? edge.w / edge.n : 0, p: edge.prior })),
      root,
      rootValue,
      reused: started.reused,
      inheritedVisits,
      backend: model.backend || "cpu",
      nodeCount: session ? session.nodeCount : null,
      edgeCount: session ? session.edgeCount : null,
      budgetExhausted: session ? session.budgetExhausted : false,
    };
  }

  async function search(model, rootState, options = {}) {
    if (model && model.gpuRunner) return searchGpu(model, rootState, options);
    return searchCpu(model, rootState, options);
  }

  async function fetchVerifiedBytes(url, expectedSha256) {
    const resp = await fetch(url);
    assert(resp.ok, `weights HTTP ${resp.status}`);
    const buffer = await resp.arrayBuffer();
    if (expectedSha256) {
      assert(global.crypto && global.crypto.subtle, "WebCrypto SHA-256 support required");
      const digest = await global.crypto.subtle.digest("SHA-256", buffer);
      const actual = Array.from(new Uint8Array(digest), (v) => v.toString(16).padStart(2, "0")).join("");
      assert(actual === expectedSha256, `weights SHA-256 mismatch: ${actual}`);
    }
    return buffer;
  }

  async function load(manifestUrl, options = {}) {
    const manifestResponse = await fetch(manifestUrl);
    assert(manifestResponse.ok, `manifest HTTP ${manifestResponse.status}`);
    const manifest = await manifestResponse.json();
    const wantsWebGpu = options.preferWebGpu !== false &&
      (manifest.format === "XQPVRN02" || manifest.backend === "webgpu");

    if (wantsWebGpu) {
      try {
        assert(typeof navigator !== "undefined" && navigator.gpu, "WebGPU not available in this browser");
        const buffer = await fetchVerifiedBytes(manifest.file, manifest.sha256);
        const model = parseModel(buffer);
        model.manifest = manifest;
        model.gpuRunner = await createWebGpuRunner(model, options);
        model.backend = "webgpu";
        return model;
      } catch (err) {
        if (manifest.fallback_channel) {
          console.info("[AlphaZeroGomokuV3] WebGPU unavailable, falling back to stable CPU model:", err.message || err);
          const fbUrl = manifest.fallback_channel + (manifest.fallback_channel.includes("?") ? "" : "?cb=" + Date.now());
          const fbModel = await load(fbUrl, Object.assign({}, options, { preferWebGpu: false }));
          fbModel.backend = "cpu-fallback";
          fbModel.fallbackReason = err.message || String(err);
          return fbModel;
        }
        throw err;
      }
    }

    const buffer = await fetchVerifiedBytes(manifest.file, manifest.sha256);
    const model = parseModel(buffer);
    model.manifest = manifest;
    model.backend = options.preferWebGpu === false && manifest.channel === "stable" ? "cpu-fallback" : "cpu";
    return model;
  }

  // Worker-pool helpers for CPU fallback path
  function createSearchPool(modelBytes, workerCount, makeWorker) {
    const workers = [];
    let readyLeft = workerCount;
    let terminated = false;
    const idle = [];
    const waiters = new Map();
    let readyResolve;
    const readyPromise = new Promise((resolve) => { readyResolve = resolve; });
    for (let i = 0; i < workerCount; i++) {
      const w = makeWorker();
      w.onMessage((m) => {
        if (m.ok) {
          idle.push(w);
          if (--readyLeft === 0) readyResolve();
          return;
        }
        idle.push(w);
        const resolve = waiters.get(m.id);
        waiters.delete(m.id);
        if (resolve) resolve(m);
      });
      workers.push(w);
    }
    const init = { type: "init", id: 0, bytes: modelBytes };
    for (const w of workers) w.post(init);
    return {
      ready: () => readyPromise,
      size: () => workerCount,
      take: () => (terminated ? null : idle.pop() || null),
      release: (w) => { if (!terminated) idle.push(w); },
      exec: (w, msg) => new Promise((resolve) => {
        waiters.set(msg.id, resolve);
        w.post(msg);
      }),
      terminate: () => { terminated = true; for (const w of workers) w.terminate(); },
    };
  }

  async function searchPooled(pool, rootState, options = {}) {
    const simulations = Math.max(1, options.simulations || 60);
    const cPuct = options.cPuct == null ? 1.5 : options.cPuct;
    const fpu = options.fpu || 0;
    const session = options.session || null;
    if (session && !sameState(session.rootState, rootState)) session.align(rootState);
    const started = session ? session.begin(rootState) : { root: newNode(), token: 0, reused: false };
    const root = started.root;
    const inheritedVisits = root.n;
    const pending = new Map();
    const resolved = [];
    let notify = null, done = 0, seq = 0, cancelled = false;
    const inFlight = new Set();

    let rootValue = null;
    if (root.edges == null) {
      const worker = pool.take();
      assert(worker, "pool has no worker for root expansion");
      const id = ++seq;
      const m = await pool.exec(worker, { type: "eval", id, board: rootState.board, currentPlayer: rootState.currentPlayer, lastAction: rootState.lastAction });
      rootValue = m.value;
      expandWithPolicy(root, rootState, m.policy, session);
    }

    const checkStop = () =>
      (session && session.cancelled(started.token, options.shouldStop)) ||
      (!session && options.shouldStop && options.shouldStop());

    while (done < simulations) {
      if (checkStop()) { cancelled = true; break; }
      if (session && session.budgetExhausted) break;
      while (done + pending.size < simulations) {
        if (session && session.budgetExhausted) break;
        const worker = pool.take();
        if (!worker) break;
        const state = cloneState(rootState);
        let node = root;
        const path = [];
        let needEval = false, evalNode = null, termValue = 0, busyLeaf = false;
        while (true) {
          if (state.result !== 0) { termValue = terminalValue(state); break; }
          if (node.edges == null) {
            if (inFlight.has(node)) { busyLeaf = true; break; }
            needEval = true; evalNode = node; break;
          }
          const parentQ = node.n > 0 ? node.w / node.n : 0;
          const sqrtN = Math.sqrt(Math.max(1, node.n));
          let best = node.edges[0], bestScore = -Infinity;
          for (const edge of node.edges) {
            const q = edge.n > 0 ? edge.w / edge.n : parentQ - fpu;
            const u = cPuct * edge.prior * sqrtN / (1 + edge.n);
            const score = q + u;
            if (score > bestScore) { bestScore = score; best = edge; }
          }
          path.push([node, best]);
          applyMove(state, best.action);
          if (best.child == null) {
            best.child = session ? session.allocateNode() : newNode();
            if (best.child == null) { termValue = 0; break; }
          }
          node = best.child;
        }
        if (busyLeaf) { pool.release(worker); break; }
        if (needEval) {
          backprop(path, -1, 1);
          inFlight.add(evalNode);
          const id = ++seq;
          pending.set(id, true);
          pool.exec(worker, { type: "eval", id, board: state.board, currentPlayer: state.currentPlayer, lastAction: state.lastAction })
            .then((m) => {
              resolved.push({ id, path, node: evalNode, state, policy: m.policy, value: m.value });
              if (notify) { const n = notify; notify = null; n(); }
            });
        } else {
          pool.release(worker);
          backprop(path, termValue, 1);
          done++;
        }
      }
      while (resolved.length && done < simulations) {
        const leaf = resolved.shift();
        if (!pending.delete(leaf.id)) continue;
        inFlight.delete(leaf.node);
        backprop(leaf.path, -1, -1);
        expandWithPolicy(leaf.node, leaf.state, leaf.policy, session);
        backprop(leaf.path, leaf.value, 1);
        done++;
      }
      if (done < simulations && pending.size > 0 && resolved.length === 0) {
        await new Promise((resolve) => { notify = resolve; });
      }
    }

    if (cancelled) {
      while (pending.size > 0) {
        if (resolved.length === 0) await new Promise((resolve) => { notify = resolve; });
        while (resolved.length) {
          const leaf = resolved.shift();
          if (!pending.delete(leaf.id)) continue;
          inFlight.delete(leaf.node);
          backprop(leaf.path, -1, -1);
        }
      }
      return { cancelled: true, action: -1, visits: [], root };
    }

    assert(root.edges && root.edges.length, "search root has no candidate moves");
    let best = root.edges[0];
    for (const edge of root.edges) if (edge.n > best.n) best = edge;
    if (rootValue == null && root.n > 0) rootValue = Math.max(-1, Math.min(1, root.w / root.n));
    return {
      action: best.action,
      visits: root.edges.map((edge) => ({ action: edge.action, n: edge.n, q: edge.n ? edge.w / edge.n : 0, p: edge.prior })),
      root,
      rootValue,
      reused: started.reused,
      inheritedVisits,
      backend: "cpu-pooled",
    };
  }

  const api = {
    SIZE,
    CELLS,
    f16ToF32,
    packConvGpu,
    encodeBoard,
    parseModel,
    load,
    forward,
    forwardAsync,
    forwardHeadsFromConvOutputs,
    foldLayerF64,
    createWebGpuRunner,
    WGSL_IM2COL,
    WGSL_SGEMM,
    legalSoftmax,
    candidateActions,
    checkWin,
    applyMove,
    search,
    SearchSession,
    searchPooled,
    createSearchPool,
    expandWithPolicy,
    createState(board, currentPlayer, lastAction = -1) {
      const cells = board instanceof Int8Array ? new Int8Array(board) : Int8Array.from(board || new Array(CELLS).fill(0));
      let moveCount = 0;
      for (const value of cells) if (value !== 0) moveCount++;
      return { board: cells, currentPlayer: currentPlayer || (moveCount % 2 === 0 ? 1 : -1), moveCount, lastAction, result: 0 };
    },
  };

  global.AlphaZeroGomokuV3 = api;
  if (!global.AlphaZeroGomoku) global.AlphaZeroGomoku = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : window);

(function (global) {
  const isWorker = typeof global.window === "undefined" && typeof global.importScripts === "function";
  if (isWorker) {
    let model = null;
    global.onmessage = (e) => {
      const m = e.data;
      if (m.type === "init") {
        model = global.AlphaZeroGomokuV3.parseModel(m.bytes);
        global.postMessage({ id: m.id, ok: true });
        return;
      }
      if (m.type === "eval") {
        const AZ = global.AlphaZeroGomokuV3;
        const out = AZ.forward(model, m.board, m.currentPlayer, m.lastAction);
        const policy = AZ.legalSoftmax(out.policyLogits, m.board);
        global.postMessage({ id: m.id, policy, value: out.value }, [policy.buffer]);
      }
    };
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
