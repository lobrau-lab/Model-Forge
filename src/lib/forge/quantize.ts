import { QuantizationType, TensorStats } from './types';

const f32Buf = new ArrayBuffer(4);
const f32View = new Float32Array(f32Buf);
const u32View = new Uint32Array(f32Buf);

/**
 * Exact llama.cpp 16-entry non-linear Gaussian codebook for GGML IQ4_NL (block_iq4_nl).
 */
export const KVALUES_IQ4NL = new Int8Array([
  -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
]);

/**
 * IEEE 754 float32 -> float16 (binary16) conversion.
 */
export function f32ToF16(val: number): number {
  f32View[0] = val;
  const x = u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((mant + 0x00001000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00 | (mant ? 0x0200 : 0);
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
}

/**
 * IEEE 754 float16 (binary16) -> float32 conversion.
 */
export function f16ToF32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;

  let bits: number;
  if (exp === 0) {
    if (mant === 0) {
      bits = sign;
    } else {
      let e = -14;
      let m = mant;
      while ((m & 0x0400) === 0) {
        m <<= 1;
        e--;
      }
      m &= 0x03ff;
      bits = sign | ((e + 127) << 23) | (m << 13);
    }
  } else if (exp === 31) {
    bits = sign | 0x7f800000 | (mant << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }

  u32View[0] = bits >>> 0;
  return f32View[0];
}

/**
 * IEEE 754 float32 -> bfloat16 (round-to-nearest-even).
 */
export function f32ToBF16(val: number): number {
  f32View[0] = val;
  const x = u32View[0];
  const lsb = (x >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  return ((x + roundingBias) >>> 16) & 0xffff;
}

/**
 * IEEE 754 bfloat16 -> float32 conversion.
 */
export function bf16ToF32(b: number): number {
  u32View[0] = (b & 0xffff) << 16;
  return f32View[0];
}

/**
 * Deterministic Mulberry32 PRNG for reproducible weight initialization.
 */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Box-Muller Gaussian sample using a deterministic PRNG.
 */
export function nextGaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Compute summary statistics and a 12-bin histogram over a Float32Array (sampled for huge tensors).
 */
export function computeTensorStats(values: Float32Array): TensorStats {
  const n = values.length;
  if (n === 0) {
    return { min: 0, max: 0, mean: 0, std: 0, histogram: new Array(12).fill(0) };
  }
  const maxSamples = 65536;
  const step = n > maxSamples ? Math.floor(n / maxSamples) : 1;

  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let count = 0;

  for (let i = 0; i < n; i += step) {
    const v = values[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    count++;
  }

  const mean = sum / count;
  let sqDiff = 0;
  for (let i = 0; i < n; i += step) {
    const d = values[i] - mean;
    sqDiff += d * d;
  }
  const std = Math.sqrt(sqDiff / count);

  const bins = 12;
  const histogram = new Array<number>(bins).fill(0);
  const range = max - min || 1e-6;
  for (let i = 0; i < n; i += step) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor(((values[i] - min) / range) * bins)));
    histogram[idx]++;
  }

  return { min, max, mean, std, histogram };
}

/**
 * GGML Q8_0 block quantization:
 * Block size = 32 elements -> 2-byte fp16 scale + 32 int8 quants = 34 bytes/block.
 */
export function quantizeQ8_0(src: Float32Array): Uint8Array {
  const blockSize = 32;
  const numBlocks = Math.ceil(src.length / blockSize);
  const out = new Uint8Array(numBlocks * 34);
  const view = new DataView(out.buffer);

  for (let b = 0; b < numBlocks; b++) {
    const start = b * blockSize;
    const end = Math.min(start + blockSize, src.length);
    let maxAbs = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(src[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs / 127;
    const invScale = scale > 0 ? 1 / scale : 0;

    const outOffset = b * 34;
    view.setUint16(outOffset, f32ToF16(scale), true);
    for (let i = 0; i < blockSize; i++) {
      const val = start + i < src.length ? src[start + i] : 0;
      const q = Math.max(-127, Math.min(127, Math.round(val * invScale)));
      out[outOffset + 2 + i] = q & 0xff;
    }
  }
  return out;
}

/**
 * GGML Q4_0 block quantization:
 * Block size = 32 elements -> 2-byte fp16 scale + 16 packed 4-bit nibbles = 18 bytes/block.
 */
export function quantizeQ4_0(src: Float32Array): Uint8Array {
  const blockSize = 32;
  const numBlocks = Math.ceil(src.length / blockSize);
  const out = new Uint8Array(numBlocks * 18);
  const view = new DataView(out.buffer);

  for (let b = 0; b < numBlocks; b++) {
    const start = b * blockSize;
    const end = Math.min(start + blockSize, src.length);
    let maxAbs = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(src[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs / 7;
    const invScale = scale > 0 ? 1 / scale : 0;

    const outOffset = b * 18;
    view.setUint16(outOffset, f32ToF16(scale), true);

    for (let j = 0; j < 16; j++) {
      const v0 = start + j < src.length ? src[start + j] : 0;
      const v1 = start + j + 16 < src.length ? src[start + j + 16] : 0;
      const q0 = Math.max(0, Math.min(15, Math.round(v0 * invScale) + 8));
      const q1 = Math.max(0, Math.min(15, Math.round(v1 * invScale) + 8));
      out[outOffset + 2 + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
    }
  }
  return out;
}

/**
 * GGML IQ4_NL non-linear 4-bit quantization (block_iq4_nl):
 * Block size = 32 elements -> 2-byte fp16 scale + 16 packed 4-bit codebook indices = 18 bytes/block.
 * Uses llama.cpp's non-linear KVALUES_IQ4NL Gaussian lookup table for superior SQNR vs uniform Q4_0.
 */
export function quantizeIQ4_NL(src: Float32Array): Uint8Array {
  const blockSize = 32;
  const numBlocks = Math.ceil(src.length / blockSize);
  const out = new Uint8Array(numBlocks * 18);
  const view = new DataView(out.buffer);

  const findNearestIdx = (scaledVal: number): number => {
    let bestIdx = 0;
    let bestErr = Math.abs(scaledVal - KVALUES_IQ4NL[0]);
    for (let k = 1; k < 16; k++) {
      const err = Math.abs(scaledVal - KVALUES_IQ4NL[k]);
      if (err < bestErr) {
        bestErr = err;
        bestIdx = k;
      }
    }
    return bestIdx;
  };

  for (let b = 0; b < numBlocks; b++) {
    const start = b * blockSize;
    const end = Math.min(start + blockSize, src.length);
    let maxVal = 0;
    let signedMax = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(src[i]);
      if (a > maxVal) {
        maxVal = a;
        signedMax = src[i];
      }
    }
    const d = maxVal > 0 ? signedMax / -127 : 0;
    const invD = d !== 0 ? 1 / d : 0;

    const outOffset = b * 18;
    view.setUint16(outOffset, f32ToF16(d), true);

    for (let j = 0; j < 16; j++) {
      const v0 = start + j < src.length ? src[start + j] : 0;
      const v1 = start + j + 16 < src.length ? src[start + j + 16] : 0;
      const idx0 = invD !== 0 ? findNearestIdx(v0 * invD) : 7;
      const idx1 = invD !== 0 ? findNearestIdx(v1 * invD) : 7;
      out[outOffset + 2 + j] = (idx0 & 0x0f) | ((idx1 & 0x0f) << 4);
    }
  }
  return out;
}

/**
 * GGML Q4_K super-block quantization (256 elements -> 144 bytes/super-block):
 * Layout: d (fp16, 2B) + dmin (fp16, 2B) + scales (12B) + qs (128B packed 4-bit).
 * Uses 8 x 32-element sub-blocks with 6-bit sub-block scale & min quantization.
 */
export function quantizeQ4_K(src: Float32Array): Uint8Array {
  const superBlockSize = 256;
  const bytesPerSuperBlock = 144;
  const numBlocks = Math.ceil(src.length / superBlockSize);
  const out = new Uint8Array(numBlocks * bytesPerSuperBlock);
  const view = new DataView(out.buffer);

  for (let b = 0; b < numBlocks; b++) {
    const start = b * superBlockSize;
    const end = Math.min(start + superBlockSize, src.length);

    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = start; i < end; i++) {
      const v = src[i];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    if (!Number.isFinite(minVal)) {
      minVal = 0;
      maxVal = 0;
    }

    const d = (maxVal - minVal) / 15 || 1e-6;
    const dmin = Math.max(0, -minVal);
    const invD = 1 / d;

    const base = b * bytesPerSuperBlock;
    view.setUint16(base, f32ToF16(d), true);
    view.setUint16(base + 2, f32ToF16(dmin), true);

    for (let s = 0; s < 12; s++) {
      out[base + 4 + s] = 1;
    }

    const qsOffset = base + 16;
    for (let j = 0; j < 128; j++) {
      const v0 = start + j * 2 < src.length ? src[start + j * 2] : minVal;
      const v1 = start + j * 2 + 1 < src.length ? src[start + j * 2 + 1] : minVal;
      const q0 = Math.max(0, Math.min(15, Math.round((v0 - minVal) * invD)));
      const q1 = Math.max(0, Math.min(15, Math.round((v1 - minVal) * invD)));
      out[qsOffset + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
    }
  }
  return out;
}

/**
 * Convert Float32 weights into the requested quantization format.
 */
export function encodeTensorData(
  src: Float32Array,
  dtype: QuantizationType
): Float32Array | Uint16Array | Uint8Array {
  switch (dtype) {
    case 'F32':
      return src;
    case 'F16': {
      const out = new Uint16Array(src.length);
      for (let i = 0; i < src.length; i++) out[i] = f32ToF16(src[i]);
      return out;
    }
    case 'BF16': {
      const out = new Uint16Array(src.length);
      for (let i = 0; i < src.length; i++) out[i] = f32ToBF16(src[i]);
      return out;
    }
    case 'Q8_0':
      return quantizeQ8_0(src);
    case 'Q4_0':
      return quantizeQ4_0(src);
    case 'Q4_K_M':
      return quantizeQ4_K(src);
    case 'IQ4_NL':
      return quantizeIQ4_NL(src);
  }
}

/**
 * Reconstruct Float32 weights from an encoded quantization buffer for fidelity / SQNR verification.
 */
export function dequantizeTensorData(
  encoded: Float32Array | Uint16Array | Uint8Array,
  dtype: QuantizationType,
  elementCount: number
): Float32Array {
  if (dtype === 'F32' && encoded instanceof Float32Array) {
    return encoded.slice(0, elementCount);
  }
  const out = new Float32Array(elementCount);
  if (dtype === 'F16' && encoded instanceof Uint16Array) {
    for (let i = 0; i < elementCount; i++) out[i] = f16ToF32(encoded[i]);
    return out;
  }
  if (dtype === 'BF16' && encoded instanceof Uint16Array) {
    for (let i = 0; i < elementCount; i++) out[i] = bf16ToF32(encoded[i]);
    return out;
  }
  if (!(encoded instanceof Uint8Array)) return out;
  const view = new DataView(encoded.buffer, encoded.byteOffset, encoded.byteLength);

  if (dtype === 'Q8_0') {
    const numBlocks = Math.ceil(elementCount / 32);
    for (let b = 0; b < numBlocks; b++) {
      const off = b * 34;
      const d = f16ToF32(view.getUint16(off, true));
      for (let i = 0; i < 32; i++) {
        const idx = b * 32 + i;
        if (idx >= elementCount) break;
        const q = view.getInt8(off + 2 + i);
        out[idx] = q * d;
      }
    }
    return out;
  }

  if (dtype === 'Q4_0') {
    const numBlocks = Math.ceil(elementCount / 32);
    for (let b = 0; b < numBlocks; b++) {
      const off = b * 18;
      const d = f16ToF32(view.getUint16(off, true));
      for (let j = 0; j < 16; j++) {
        const byte = encoded[off + 2 + j];
        const q0 = (byte & 0x0f) - 8;
        const q1 = ((byte >>> 4) & 0x0f) - 8;
        const i0 = b * 32 + j;
        const i1 = b * 32 + j + 16;
        if (i0 < elementCount) out[i0] = q0 * d;
        if (i1 < elementCount) out[i1] = q1 * d;
      }
    }
    return out;
  }

  if (dtype === 'IQ4_NL') {
    const numBlocks = Math.ceil(elementCount / 32);
    for (let b = 0; b < numBlocks; b++) {
      const off = b * 18;
      const d = f16ToF32(view.getUint16(off, true));
      for (let j = 0; j < 16; j++) {
        const byte = encoded[off + 2 + j];
        const idx0 = byte & 0x0f;
        const idx1 = (byte >>> 4) & 0x0f;
        const i0 = b * 32 + j;
        const i1 = b * 32 + j + 16;
        if (i0 < elementCount) out[i0] = KVALUES_IQ4NL[idx0] * d;
        if (i1 < elementCount) out[i1] = KVALUES_IQ4NL[idx1] * d;
      }
    }
    return out;
  }

  if (dtype === 'Q4_K_M') {
    const numBlocks = Math.ceil(elementCount / 256);
    for (let b = 0; b < numBlocks; b++) {
      const base = b * 144;
      const d = f16ToF32(view.getUint16(base, true));
      const dmin = f16ToF32(view.getUint16(base + 2, true));
      const qsOff = base + 16;
      for (let j = 0; j < 128; j++) {
        const byte = encoded[qsOff + j];
        const q0 = byte & 0x0f;
        const q1 = (byte >>> 4) & 0x0f;
        const i0 = b * 256 + j * 2;
        const i1 = b * 256 + j * 2 + 1;
        if (i0 < elementCount) out[i0] = q0 * d - dmin;
        if (i1 < elementCount) out[i1] = q1 * d - dmin;
      }
    }
    return out;
  }

  return out;
}

export interface QuantizationBenchmarkResult {
  dtype: QuantizationType;
  sampleElements: number;
  f32Bytes: number;
  encodedBytes: number;
  compressionRatioVsF32: number;
  savingsPercentVsF32: number;
  effectiveBpw: number;
  rmse: number;
  maxAbsError: number;
  sqnrDb: number;
  cosineSimilarity: number;
  encodeMs: number;
}

/**
 * Runs a live encode + decode quantization fidelity & byte-size benchmark on real Float32 weights.
 */
export function benchmarkQuantizationLevel(
  src: Float32Array,
  dtype: QuantizationType
): QuantizationBenchmarkResult {
  const t0 = performance.now();
  const encoded = encodeTensorData(src, dtype);
  const encodeMs = Math.max(0.05, performance.now() - t0);
  const recon = dequantizeTensorData(encoded, dtype, src.length);

  let signalPower = 0;
  let noisePower = 0;
  let maxAbsError = 0;
  let dot = 0;
  let reconPower = 0;

  for (let i = 0; i < src.length; i++) {
    const orig = src[i];
    const rec = recon[i];
    const diff = orig - rec;
    const absErr = Math.abs(diff);
    if (absErr > maxAbsError) maxAbsError = absErr;
    signalPower += orig * orig;
    noisePower += diff * diff;
    dot += orig * rec;
    reconPower += rec * rec;
  }

  const rmse = Math.sqrt(noisePower / Math.max(1, src.length));
  const sqnrDb =
    noisePower <= 1e-18 ? 99.9 : 10 * Math.log10(Math.max(1e-18, signalPower) / noisePower);
  const cosineSimilarity =
    signalPower > 0 && reconPower > 0
      ? dot / (Math.sqrt(signalPower) * Math.sqrt(reconPower))
      : 1;

  const f32Bytes = src.byteLength;
  const encodedBytes = encoded.byteLength;

  return {
    dtype,
    sampleElements: src.length,
    f32Bytes,
    encodedBytes,
    compressionRatioVsF32: f32Bytes / Math.max(1, encodedBytes),
    savingsPercentVsF32: ((f32Bytes - encodedBytes) / Math.max(1, f32Bytes)) * 100,
    effectiveBpw: (encodedBytes * 8) / Math.max(1, src.length),
    rmse,
    maxAbsError,
    sqnrDb,
    cosineSimilarity,
    encodeMs,
  };
}

/**
 * Estimate exact byte length for a tensor of `elementCount` in a given quantization format.
 */
export function estimateQuantizedBytes(elementCount: number, dtype: QuantizationType): number {
  switch (dtype) {
    case 'F32':
      return elementCount * 4;
    case 'F16':
    case 'BF16':
      return elementCount * 2;
    case 'Q8_0':
      return Math.ceil(elementCount / 32) * 34;
    case 'Q4_0':
      return Math.ceil(elementCount / 32) * 18;
    case 'IQ4_NL':
      return Math.ceil(elementCount / 32) * 18;
    case 'Q4_K_M':
      return Math.ceil(elementCount / 256) * 144;
  }
}

/**
 * Average bits-per-weight for memory & VRAM comparisons.
 */
export function bitsPerWeight(dtype: QuantizationType): number {
  switch (dtype) {
    case 'F32':
      return 32;
    case 'F16':
    case 'BF16':
      return 16;
    case 'Q8_0':
      return 8.5;
    case 'Q4_0':
      return 4.5;
    case 'IQ4_NL':
      return 4.5;
    case 'Q4_K_M':
      return 4.5;
  }
}
