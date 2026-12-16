import { ModelArchitecture, QuantizationType } from './types';
import { auditArchitecture, getKVDim } from './generator';
import { bitsPerWeight } from './quantize';

export interface MemoryBreakdown {
  quantization: QuantizationType;
  weightsBytes: number;
  kvCacheBytes: number;
  activationsBytes: number;
  overheadBytes: number;
  totalBytes: number;
  flopsPerToken: number;
}

export interface HardwareProfile {
  name: string;
  vramGB: number;
  bandwidthGBs: number;
  tier: string;
}

export const HARDWARE_PROFILES: HardwareProfile[] = [
  { name: 'Consumer Laptop GPU', vramGB: 8, bandwidthGBs: 256, tier: 'Edge / Mobile' },
  { name: 'Apple Silicon Unified 16GB', vramGB: 12, bandwidthGBs: 200, tier: 'Desktop Unified' },
  { name: 'RTX 4090 / 3090', vramGB: 24, bandwidthGBs: 1008, tier: 'Workstation' },
  { name: 'Apple Silicon Studio 64GB', vramGB: 48, bandwidthGBs: 400, tier: 'Local Studio' },
  { name: 'NVIDIA H100 / A100 80GB', vramGB: 80, bandwidthGBs: 3350, tier: 'Datacenter' },
];

export function estimateMemoryProfile(
  arch: ModelArchitecture,
  quantization: QuantizationType,
  contextTokens: number,
  batchSize = 1,
  kvCacheBytesPerElem = 2 // FP16 KV cache by default
): MemoryBreakdown {
  const audit = auditArchitecture(arch);
  const bpw = bitsPerWeight(quantization);
  const weightsBytes = Math.round((audit.paramCount * bpw) / 8);

  // KV Cache calculation depends on architecture paradigm
  let kvCacheBytes = 0;
  if (arch.architecture === 'mamba') {
    // SSM has O(1) constant state memory independent of sequence length
    const dInner = Math.max(arch.hiddenSize, arch.intermediateSize);
    const dState = arch.ssmStateSize || 16;
    const dConv = arch.convKernelSize || 4;
    kvCacheBytes = batchSize * arch.numLayers * (dInner * dState + dInner * dConv) * 4;
  } else if (arch.architecture === 'deepseek-mla') {
    // MLA caches compressed latent KV rank + rope key dim instead of full KV heads
    const kvRank = arch.kvLoraRank || 64;
    const ropeDim = Math.max(16, Math.floor(arch.hiddenSize / Math.max(1, arch.numHeads) / 2));
    kvCacheBytes = batchSize * arch.numLayers * contextTokens * (kvRank + ropeDim) * kvCacheBytesPerElem;
  } else {
    // Standard MHA/GQA/MQA KV cache: 2 (K+V) * layers * effectiveSeq * kvDim * dtypeBytes
    const effectiveSeq =
      arch.slidingWindow && arch.slidingWindow > 0
        ? Math.min(contextTokens, arch.slidingWindow)
        : contextTokens;
    const kvDim = getKVDim(arch);
    kvCacheBytes = batchSize * 2 * arch.numLayers * effectiveSeq * kvDim * kvCacheBytesPerElem;
  }

  // Forward pass working activation buffer (rough fp16 estimate)
  const activationsBytes =
    batchSize * (arch.hiddenSize * 8 + arch.intermediateSize * 3) * 2 * Math.min(contextTokens, 512);

  // Runtime + CUDA/Metal allocator overhead (~8% + 128MB base)
  const overheadBytes = Math.round((weightsBytes + kvCacheBytes) * 0.08 + 64 * 1024 * 1024);
  const totalBytes = weightsBytes + kvCacheBytes + activationsBytes + overheadBytes;

  // Approximate FLOPs per generated token: 2 * active non-embedding params
  const nonEmbedActive = Math.max(0, audit.activeParamCount - arch.vocabSize * arch.hiddenSize);
  const flopsPerToken = 2 * nonEmbedActive;

  return {
    quantization,
    weightsBytes,
    kvCacheBytes,
    activationsBytes,
    overheadBytes,
    totalBytes,
    flopsPerToken,
  };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
  return `${(bytes / 1024 / 1024 / 1024).toFixed(2)} GB`;
}

export function formatParams(count: number): string {
  if (count >= 1e9) return `${(count / 1e9).toFixed(2)}B`;
  if (count >= 1e6) return `${(count / 1e6).toFixed(2)}M`;
  if (count >= 1e3) return `${(count / 1e3).toFixed(1)}K`;
  return String(count);
}
