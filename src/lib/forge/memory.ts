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
  mtpSpeedupFactor: number;
  inM5SweetSpot: boolean; // 10-15 GB target envelope
}

export interface HardwareProfile {
  name: string;
  vramGB: number;
  bandwidthGBs: number;
  tier: string;
  isM5?: boolean;
  neuralAccelBoost?: number; // M5 GPU Neural Accelerator Q4/FP16 matrix efficiency multiplier
}

export const HARDWARE_PROFILES: HardwareProfile[] = [
  { name: 'Apple M5 Unified 16GB', vramGB: 12, bandwidthGBs: 153, tier: 'M5 Base (Neural GPU)', isM5: true, neuralAccelBoost: 1.18 },
  { name: 'Apple M5 Unified 24GB', vramGB: 18, bandwidthGBs: 153, tier: 'M5 Base 24GB (10–15 GB Target)', isM5: true, neuralAccelBoost: 1.18 },
  { name: 'Apple M5 Pro 48GB', vramGB: 36, bandwidthGBs: 307, tier: 'M5 Pro Neural Studio', isM5: true, neuralAccelBoost: 1.24 },
  { name: 'Apple M5 Max 64GB', vramGB: 52, bandwidthGBs: 614, tier: 'M5 Max High-Bandwidth', isM5: true, neuralAccelBoost: 1.28 },
  { name: 'RTX 4090 / 3090 24GB', vramGB: 24, bandwidthGBs: 1008, tier: 'Desktop GPU' },
  { name: 'NVIDIA H100 80GB', vramGB: 80, bandwidthGBs: 3350, tier: 'Datacenter' },
];

export interface ReferenceBenchmarkModel {
  id: string;
  name: string;
  role: 'Low Bar' | 'High Bar';
  totalParamsB: number;
  activeParamsB: number;
  q4SizeGB: number;
  kvCache32kGB: number;
  m5ProTokPerSec: number;
  architectureSummary: string;
}

export const REFERENCE_BARS: ReferenceBenchmarkModel[] = [
  {
    id: 'qwen2.5-14b',
    name: 'Qwen 2.5 14B Dense',
    role: 'Low Bar',
    totalParamsB: 14.7,
    activeParamsB: 14.7,
    q4SizeGB: 9.0,
    kvCache32kGB: 3.1,
    m5ProTokPerSec: 24.5,
    architectureSummary: '48L Dense GQA (40Q/8KV) · QKV Bias · No MTP · Standard KV',
  },
  {
    id: 'qwen3.5-hybrid',
    name: 'Qwen 3.5 Hybrid MoE (~27B-A3B)',
    role: 'High Bar',
    totalParamsB: 27.0,
    activeParamsB: 3.2,
    q4SizeGB: 15.2,
    kvCache32kGB: 0.65,
    m5ProTokPerSec: 78.0,
    architectureSummary: '3:1 Gated DeltaNet + QK-Norm GQA · Sparse MoE · MTP Speculative',
  },
];

export function estimateMemoryProfile(
  arch: ModelArchitecture,
  quantization: QuantizationType,
  contextTokens: number,
  batchSize = 1,
  kvCacheBytesPerElem = 2
): MemoryBreakdown {
  const audit = auditArchitecture(arch);
  const bpw = bitsPerWeight(quantization);
  const weightsBytes = Math.round((audit.paramCount * bpw) / 8);

  let kvCacheBytes = 0;
  if (arch.architecture === 'mamba') {
    const dInner = Math.max(arch.hiddenSize, arch.intermediateSize);
    const dState = arch.ssmStateSize || 16;
    const dConv = arch.convKernelSize || 4;
    kvCacheBytes = batchSize * arch.numLayers * (dInner * dState + dInner * dConv) * 4;
  } else if (arch.architecture === 'deepseek-mla') {
    const kvRank = arch.kvLoraRank || 64;
    const ropeDim = Math.max(16, Math.floor(arch.hiddenSize / Math.max(1, arch.numHeads) / 2));
    kvCacheBytes = batchSize * arch.numLayers * contextTokens * (kvRank + ropeDim) * kvCacheBytesPerElem;
  } else if (arch.architecture === 'hybrid-deltanet') {
    const ratio = Math.max(1, arch.hybridRatio ?? 3);
    const fullAttnLayers = Math.max(1, Math.floor(arch.numLayers / (ratio + 1)));
    const deltaLayers = arch.numLayers - fullAttnLayers;
    const kvDim = getKVDim(arch);
    const fullKv = batchSize * 2 * fullAttnLayers * contextTokens * kvDim * kvCacheBytesPerElem;
    // DeltaNet recurrent state is O(1): headDim * headDim per head in FP16
    const headDim = arch.headDim || Math.floor(arch.hiddenSize / Math.max(1, arch.numHeads));
    const deltaState = batchSize * deltaLayers * arch.numHeads * headDim * headDim * 2;
    kvCacheBytes = fullKv + deltaState;
  } else {
    const effectiveSeq =
      arch.slidingWindow && arch.slidingWindow > 0
        ? Math.min(contextTokens, arch.slidingWindow)
        : contextTokens;
    const kvDim = getKVDim(arch);
    kvCacheBytes = batchSize * 2 * arch.numLayers * effectiveSeq * kvDim * kvCacheBytesPerElem;
  }

  const activationsBytes =
    batchSize * (arch.hiddenSize * 8 + arch.intermediateSize * 3) * 2 * Math.min(contextTokens, 512);
  const overheadBytes = Math.round((weightsBytes + kvCacheBytes) * 0.07 + 64 * 1024 * 1024);
  const totalBytes = weightsBytes + kvCacheBytes + activationsBytes + overheadBytes;

  const loops = Math.max(1, arch.depthLoops || 1);
  const nonEmbedActive = Math.max(0, audit.activeParamCount - arch.vocabSize * arch.hiddenSize);
  const flopsPerToken = 2 * nonEmbedActive * loops;

  const mtpHeads = Math.max(0, arch.mtpHeads || 0);
  const mtpSpeedupFactor = mtpHeads > 0 ? 1 + Math.min(1.1, mtpHeads * 0.42) : 1.0;

  const weightsGB = weightsBytes / (1024 * 1024 * 1024);
  const inM5SweetSpot = weightsGB >= 9.5 && weightsGB <= 15.5;

  return {
    quantization,
    weightsBytes,
    kvCacheBytes,
    activationsBytes,
    overheadBytes,
    totalBytes,
    flopsPerToken,
    mtpSpeedupFactor,
    inM5SweetSpot,
  };
}

export function estimateHardwareTokPerSec(
  arch: ModelArchitecture,
  profile: MemoryBreakdown,
  hw: HardwareProfile
): number {
  const audit = auditArchitecture(arch);
  const activeRatio = audit.paramCount > 0 ? audit.activeParamCount / audit.paramCount : 1;
  // For sparse MoE, each decode token only streams active weights from unified memory
  const activeWeightsBytes = Math.max(1, profile.weightsBytes * activeRatio);
  const loops = Math.max(1, arch.depthLoops || 1);
  const efficiency = 0.72 * (hw.neuralAccelBoost || 1.0);
  const baseTokPerSec = (hw.bandwidthGBs * 1e9 * efficiency) / (activeWeightsBytes * loops);
  return Math.min(9999, baseTokPerSec * profile.mtpSpeedupFactor);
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
