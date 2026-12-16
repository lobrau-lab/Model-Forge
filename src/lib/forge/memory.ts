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
  physicalRamGB?: number;
  wiredCapGB?: number;
  sysctlCapGB?: number;
  bandwidthGBs: number;
  tier: string;
  isM5?: boolean;
  thermalRetention?: number; // 1.0 = active cooling, ~0.68 = fanless Air sustained
  neuralAccelBoost?: number; // Metal 4 TensorOps GPU Neural Accelerator efficiency (macOS 26.2+)
}

export const HARDWARE_PROFILES: HardwareProfile[] = [
  {
    name: 'Apple M5 32GB MacBook Pro',
    vramGB: 24,
    physicalRamGB: 32,
    wiredCapGB: 24,
    sysctlCapGB: 26,
    bandwidthGBs: 153,
    tier: '10-Core GPU Neural Accel · Active Fan · macOS 26.2+',
    isM5: true,
    thermalRetention: 0.94,
    neuralAccelBoost: 1.22,
  },
  {
    name: 'Apple M5 32GB MacBook Air',
    vramGB: 24,
    physicalRamGB: 32,
    wiredCapGB: 24,
    sysctlCapGB: 26,
    bandwidthGBs: 153,
    tier: '8/10-Core GPU Neural Accel · Fanless (~68% sustained)',
    isM5: true,
    thermalRetention: 0.68,
    neuralAccelBoost: 1.12,
  },
  {
    name: 'Apple M5 24GB Unified',
    vramGB: 18,
    physicalRamGB: 24,
    wiredCapGB: 18,
    sysctlCapGB: 20,
    bandwidthGBs: 153,
    tier: 'M5 Base 24GB · Metal 4 TensorOps',
    isM5: true,
    thermalRetention: 0.92,
    neuralAccelBoost: 1.2,
  },
  {
    name: 'Apple M5 Pro 48GB',
    vramGB: 36,
    physicalRamGB: 48,
    wiredCapGB: 36,
    sysctlCapGB: 42,
    bandwidthGBs: 307,
    tier: 'M5 Pro · Metal 4 TensorOps',
    isM5: true,
    thermalRetention: 0.96,
    neuralAccelBoost: 1.25,
  },
  {
    name: 'Apple M5 Max 64GB',
    vramGB: 52,
    physicalRamGB: 64,
    wiredCapGB: 52,
    sysctlCapGB: 58,
    bandwidthGBs: 614,
    tier: 'M5 Max High-Bandwidth',
    isM5: true,
    thermalRetention: 0.98,
    neuralAccelBoost: 1.28,
  },
  { name: 'RTX 4090 24GB (RunPod)', vramGB: 24, bandwidthGBs: 1008, tier: 'Desktop / Cloud GPU' },
  { name: 'RTX 5090 32GB (Vast/RunPod)', vramGB: 32, bandwidthGBs: 1792, tier: 'GDDR7 Cloud GPU' },
  { name: 'NVIDIA A100 80GB SXM', vramGB: 80, bandwidthGBs: 1935, tier: 'Datacenter HBM2e' },
  { name: 'NVIDIA H100 80GB SXM', vramGB: 80, bandwidthGBs: 3350, tier: 'Datacenter Hopper' },
];

export interface M5ComputeBlockSpec {
  block: string;
  specs: string;
  trainingRole: string;
  limitation: string;
}

export const M5_COMPUTE_BLOCKS: M5ComputeBlockSpec[] = [
  {
    block: 'GPU + Neural Accelerators',
    specs: '8- or 10-core GPU (dedicated tensor unit per core)',
    trainingRole: 'Primary local training engine via MLX + Metal 4 TensorOps (macOS 26.2+)',
    limitation: '153 GB/s UMA bandwidth; macOS defaults to ~24 GB wired cap on 32 GB systems',
  },
  {
    block: 'Apple Neural Engine (ANE)',
    specs: '16-core dedicated NPU (~32 MB on-chip SRAM)',
    trainingRole: 'Inference-only via Core ML; ignored by MLX',
    limitation: 'No public transformer backprop API; F16-only; private reverse-engineered paths cap ~600M params',
  },
  {
    block: 'CPU (Super + Efficiency)',
    specs: '10-core (4 super + 6 efficiency cores)',
    trainingRole: 'JSONL dataset loading, tokenization, scalar orchestration',
    limitation: 'Impractical throughput for multi-billion-parameter backpropagation',
  },
];

export interface CloudGpuOption {
  name: string;
  vramGB: number;
  bandwidthGBs: number;
  hourlyRate: string;
  bwMultipleVsM5: string;
  bestRole: string;
}

export const CLOUD_GPU_BENCHMARKS: CloudGpuOption[] = [
  {
    name: 'Apple M5 MacBook (Local)',
    vramGB: 32,
    bandwidthGBs: 153,
    hourlyRate: '$0.00/hr (owned)',
    bwMultipleVsM5: '1.0×',
    bestRole: '200–5,000 examples (<4K ctx), QLoRA/DoRA/ORPO, private data, zero setup',
  },
  {
    name: 'RTX 4090 24GB (RunPod)',
    vramGB: 24,
    bandwidthGBs: 1008,
    hourlyRate: '$0.34 Comm / $0.89 Sec',
    bwMultipleVsM5: '6.6×',
    bestRole: 'Native Unsloth CUDA speedups; tight 24 GB VRAM ceiling',
  },
  {
    name: 'RTX 5090 32GB (Vast/RunPod)',
    vramGB: 32,
    bandwidthGBs: 1792,
    hourlyRate: '$0.48–$0.69 Comm / $1.19–$1.39 Sec',
    bwMultipleVsM5: '11.7×',
    bestRole: 'Sweet-spot cloud offload for 13 GB Unsloth QLoRA & multi-epoch SFT',
  },
  {
    name: 'A100 80GB SXM (RunPod/Modal)',
    vramGB: 80,
    bandwidthGBs: 1935,
    hourlyRate: '$1.39 Comm / $1.79–$2.50 Sec',
    bwMultipleVsM5: '12.6×',
    bestRole: '8K+ long context, large batches, DPO (reference model), and GRPO rollouts',
  },
  {
    name: 'H100 80GB SXM (RunPod/Modal)',
    vramGB: 80,
    bandwidthGBs: 3350,
    hourlyRate: '$2.69 Comm / $3.95–$4.39 Sec',
    bwMultipleVsM5: '21.9×',
    bestRole: 'True hardware FP8 + FA-3 throughput; multi-day corpus runs',
  },
  {
    name: 'H200 141GB SXM (RunPod)',
    vramGB: 141,
    bandwidthGBs: 4800,
    hourlyRate: '$3.59–$5.29/hr',
    bwMultipleVsM5: '31.4×',
    bestRole: 'Full-weight BF16 AdamW retraining of 6.5B–14B models (~107–114 GB+)',
  },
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

export type TrainingMethodId =
  | 'qlora-4bit'
  | 'dora-4bit'
  | 'qlora-8bit'
  | 'lora-bf16'
  | 'orpo-4bit'
  | 'dpo-4bit'
  | 'grpo-4bit'
  | 'full-adafactor'
  | 'full-adamw';

export interface TrainingMemoryConfig {
  method: TrainingMethodId;
  seqLen: number;
  batchSize: number;
  loraRank: number;
  numTrainLayers: number; // --num-layers (adapted layers)
  gradCheckpoint: boolean;
  grpoGroupSize?: number;
}

export type M5FitVerdict = 'fits-default' | 'needs-sysctl' | 'swap-risk' | 'impossible';

export interface TrainingMemoryBreakdown {
  method: TrainingMethodId;
  label: string;
  weightsGB: number;
  gradsAndOptGB: number;
  activationsAndLogitsGB: number;
  fp32LogitsGB: number;
  workspaceGB: number;
  totalPeakGB: number;
  trainableParams: number;
  fit32GB: M5FitVerdict;
  verdictText: string;
  requiresSysctl: boolean;
}

export const TRAINING_METHOD_META: Record<
  TrainingMethodId,
  { label: string; shortLabel: string; mlxSupport: string; summary: string }
> = {
  'qlora-4bit': {
    label: 'QLoRA (4-bit MLX Base)',
    shortLabel: 'QLoRA 4-bit',
    mlxSupport: 'Native (mlx_lm.lora)',
    summary: '4-bit group_size=64 frozen base (~0.58 B/p) + BF16 low-rank adapters; optimal for 13B–24B on 32 GB M5.',
  },
  'dora-4bit': {
    label: 'DoRA (4-bit MLX Base)',
    shortLabel: 'DoRA 4-bit',
    mlxSupport: 'Native (--fine-tune-type dora)',
    summary: 'Magnitude + direction weight decomposition; best drop-in accuracy upgrade over LoRA with tiny memory overhead.',
  },
  'qlora-8bit': {
    label: 'QLoRA (8-bit MLX Base)',
    shortLabel: 'QLoRA 8-bit',
    mlxSupport: 'Native (mlx_lm.lora)',
    summary: '8-bit quantized frozen base (~1.06 B/p) + BF16 adapters; higher base fidelity for 7B–13B checkpoints.',
  },
  'lora-bf16': {
    label: 'LoRA (Native BF16 Base)',
    shortLabel: 'LoRA BF16',
    mlxSupport: 'Native (mlx_lm.lora)',
    summary: 'Full BF16 base (~2.0 B/p) + BF16 adapters; ideal for 6.5B–7B models & direct mlx_lm.fuse --export-gguf.',
  },
  'orpo-4bit': {
    label: 'ORPO Alignment (4-bit Base)',
    shortLabel: 'ORPO 4-bit',
    mlxSupport: 'mlx-lm-lora / mlx-tune',
    summary: 'Reference-free preference optimization; avoids loading a second frozen reference model in 32 GB RAM.',
  },
  'dpo-4bit': {
    label: 'DPO Alignment (4-bit + Ref Model)',
    shortLabel: 'DPO 4-bit',
    mlxSupport: 'mlx-lm-lora / mlx-tune',
    summary: 'Standard DPO keeps a frozen reference model in RAM (~2× base weight footprint unless ref logprobs are cached).',
  },
  'grpo-4bit': {
    label: 'GRPO Reasoning (4-bit, G=4)',
    shortLabel: 'GRPO 4-bit',
    mlxSupport: 'mlx-lm-lora / mlx-tune',
    summary: 'Samples G=4+ completions per prompt; high generation latency on 153 GB/s M5 — offload large runs to A100/5090.',
  },
  'full-adafactor': {
    label: 'Full Fine-Tuning (Adafactor)',
    shortLabel: 'Full Adafactor',
    mlxSupport: 'Manual / PyTorch',
    summary: 'Factored second moments cut optimizer state vs AdamW (~6.5 B/p grads+opt), still exceeds 32 GB past ~4B params.',
  },
  'full-adamw': {
    label: 'Full Fine-Tuning (AdamW FP32)',
    shortLabel: 'Full AdamW',
    mlxSupport: 'Not viable >2B on 32 GB',
    summary: 'BF16 weights + BF16 grads + FP32 master/m/v (14 B/p grads+opt); 6.5B BF16 demands ~107–114 GB (requires H200 / 2×A100).',
  },
};

/**
 * Analytical mixed-precision training memory model grounded in Apple Silicon M5 (32 GB Unified, ~24 GB Metal wired cap).
 */
export function estimateTrainingMemory(
  arch: ModelArchitecture,
  cfg: TrainingMemoryConfig
): TrainingMemoryBreakdown {
  const audit = auditArchitecture(arch);
  const totalParams = Math.max(1, audit.paramCount);
  const layers = Math.max(1, arch.numLayers);
  const adaptedLayers = Math.max(1, Math.min(layers, cfg.numTrainLayers));
  const layerRatio = adaptedLayers / layers;
  const rank = Math.max(4, cfg.loraRank);
  const batch = Math.max(1, cfg.batchSize);
  const seq = Math.max(128, cfg.seqLen);
  const h = Math.max(64, arch.hiddenSize);
  const inter = Math.max(128, arch.intermediateSize);

  const isFullFT = cfg.method === 'full-adamw' || cfg.method === 'full-adafactor';

  // Base weight bytes per parameter (matching empirical MLX group_size=64 + unquantized embed/head overhead)
  let baseBytesPerParam = 2.0; // BF16
  if (cfg.method === 'qlora-8bit') baseBytesPerParam = 1.06;
  else if (
    cfg.method === 'qlora-4bit' ||
    cfg.method === 'dora-4bit' ||
    cfg.method === 'orpo-4bit' ||
    cfg.method === 'dpo-4bit' ||
    cfg.method === 'grpo-4bit'
  ) {
    baseBytesPerParam = 0.58;
  }

  let baseWeightsBytes = totalParams * baseBytesPerParam;
  // Standard DPO holds an additional frozen reference model unless offline-cached
  if (cfg.method === 'dpo-4bit') {
    baseWeightsBytes *= 2.0;
  }

  // Estimate trainable adapter parameters across Q, K, V, O, Gate, Up, Down linear projections per adapted layer
  const kvDim = getKVDim(arch);
  const perLayerLinearPairs =
    (h + h) + // q_proj
    (h + kvDim) + // k_proj
    (h + kvDim) + // v_proj
    (h + h) + // o_proj
    (h + inter) * 3; // SwiGLU gate/up/down
  const moeAdapterMult =
    arch.numExperts && arch.numExperts > 1 ? Math.min(4, Math.sqrt(arch.expertsPerToken || 2)) : 1;
  const loraParams = adaptedLayers * rank * perLayerLinearPairs * moeAdapterMult;
  const doraMagParams = cfg.method === 'dora-4bit' ? adaptedLayers * (h * 4 + inter * 3) : 0;

  const trainableParams = isFullFT ? totalParams : Math.round(loraParams + doraMagParams);
  const adapterWeightsBytes = isFullFT ? 0 : trainableParams * 2; // BF16 adapters

  // Gradients + Optimizer States
  // Mixed-precision AdamW: 2B BF16 grad + 4B FP32 master + 4B m + 4B v = 14 bytes/trainable param
  // Adafactor: ~2B grad + ~4.5B factored states = 6.5 bytes/trainable param
  let gradsAndOptBytes = 0;
  if (cfg.method === 'full-adamw') {
    gradsAndOptBytes = trainableParams * 14;
  } else if (cfg.method === 'full-adafactor') {
    gradsAndOptBytes = trainableParams * 6.5;
  } else {
    // LoRA/QLoRA/DoRA/ORPO/DPO/GRPO adapters use FP32 AdamW states (14 bytes/trainable param)
    gradsAndOptBytes = trainableParams * 14;
  }

  // FP32 Cross-Entropy Logits Buffer: batch * seq * vocab * 4 bytes (~1.24 GB for 151.9K vocab at 2,048 seq)
  const fp32LogitsBytes = batch * seq * arch.vocabSize * 4;

  // Transformer Activations (BF16 = 2 bytes):
  // Without checkpointing: stores attention scores, QKV, SwiGLU gate/up/act across layers
  // With --grad-checkpoint: cuts intermediate activations ~6.5x (keeps layer boundaries + single recompute block)
  const effectiveBatches =
    cfg.method === 'grpo-4bit' ? batch * Math.max(2, cfg.grpoGroupSize || 4) : cfg.method === 'orpo-4bit' || cfg.method === 'dpo-4bit' ? batch * 2 : batch;

  const uncheckpointedPerLayerBytes =
    effectiveBatches * seq * (h * 10 + inter * 3 + arch.numHeads * Math.min(seq, 512) * 0.25) * 2;
  const fullActivationsBytes = uncheckpointedPerLayerBytes * (isFullFT ? layers : layers * (0.35 + 0.65 * layerRatio));
  const savedActivationsBytes = cfg.gradCheckpoint
    ? fullActivationsBytes * 0.14
    : fullActivationsBytes;

  const workspaceBytes = 1.2 * 1024 ** 3; // 1.2 GB Metal / MLX runtime workspace
  const weightsBytes = baseWeightsBytes + adapterWeightsBytes;
  const actsPlusLogitsBytes = savedActivationsBytes + fp32LogitsBytes;
  const totalBytes = weightsBytes + gradsAndOptBytes + actsPlusLogitsBytes + workspaceBytes;

  const gb = 1024 ** 3;
  const totalPeakGB = totalBytes / gb;

  let fit32GB: M5FitVerdict = 'fits-default';
  let verdictText = 'Fits comfortably under default ~24 GB Metal wired cap';
  let requiresSysctl = false;

  if (totalPeakGB > 29.0) {
    fit32GB = 'impossible';
    verdictText = 'Impossible on 32 GB M5 (OOM / severe SSD swap) — switch to 4-bit QLoRA + --grad-checkpoint or cloud GPU';
  } else if (totalPeakGB > 26.0) {
    fit32GB = 'swap-risk';
    verdictText = 'Exceeds safe Metal ceiling (swap risk) — enable --grad-checkpoint or reduce --num-layers / seq_len';
    requiresSysctl = true;
  } else if (totalPeakGB > 22.5) {
    fit32GB = 'needs-sysctl';
    verdictText = 'Borderline for default 24 GB cap — close apps or run sysctl iogpu.wired_limit_mb=26624';
    requiresSysctl = true;
  }

  return {
    method: cfg.method,
    label: TRAINING_METHOD_META[cfg.method].label,
    weightsGB: weightsBytes / gb,
    gradsAndOptGB: gradsAndOptBytes / gb,
    activationsAndLogitsGB: actsPlusLogitsBytes / gb,
    fp32LogitsGB: fp32LogitsBytes / gb,
    workspaceGB: workspaceBytes / gb,
    totalPeakGB,
    trainableParams,
    fit32GB,
    verdictText,
    requiresSysctl,
  };
}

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
  const thermal = hw.thermalRetention ?? 1.0;
  const efficiency = 0.72 * (hw.neuralAccelBoost || 1.0) * thermal;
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
