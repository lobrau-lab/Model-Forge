import { QuantizationType, TensorStats } from './types';

const f32Buf = new ArrayBuffer(4);
const f32View = new Float32Array(f32Buf);
const u32View = new Uint32Array(f32Buf);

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

    // GGML Q4_0 packs element j in low nibble and j+16 in high nibble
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
 * GGML Q4_K super-block quantization (256 elements -> 144 bytes/super-block):
 * Layout: d (fp16, 2B) + dmin (fp16, 2B) + scales (12B) + qs (128B packed 4-bit).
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

    // Fill 12-byte packed sub-block scales/mins with nominal uniform scale
    for (let s = 0; s < 12; s++) {
      out[base + 4 + s] = 1;
    }

    // Pack 256 4-bit quantized weights into 128 bytes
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
  }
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
    case 'Q4_K_M':
      return 4.5;
  }
}
