import React, { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { ModelArchitecture, QuantizationType } from '@/lib/forge/types';
import {
  CLOUD_GPU_BENCHMARKS,
  estimateHardwareTokPerSec,
  estimateMemoryProfile,
  estimateTrainingMemory,
  formatBytes,
  formatParams,
  HARDWARE_PROFILES,
  M5_COMPUTE_BLOCKS,
  REFERENCE_BARS,
  TRAINING_METHOD_META,
  TrainingMethodId,
} from '@/lib/forge/memory';
import { auditArchitecture } from '@/lib/forge/generator';

interface MemoryEstimatorProps {
  arch: ModelArchitecture;
  onSelectQuantization: (q: QuantizationType) => void;
}

const QUANT_LIST: QuantizationType[] = ['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0', 'Q4_K_M', 'IQ4_NL'];

const TRAINING_METHODS: TrainingMethodId[] = [
  'qlora-4bit',
  'dora-4bit',
  'qlora-8bit',
  'lora-bf16',
  'orpo-4bit',
  'dpo-4bit',
  'grpo-4bit',
  'full-adafactor',
  'full-adamw',
];

export function MemoryEstimator({ arch, onSelectQuantization }: MemoryEstimatorProps) {
  const [viewMode, setViewMode] = useState<'training' | 'inference'>('training');

  // Inference controls
  const [contextTokens, setContextTokens] = useState(
    Math.min(arch.maxPositionEmbeddings, 32768)
  );
  const [batchSize, setBatchSize] = useState(1);
  const [kvPrecision, setKvPrecision] = useState<number>(2);

  // 32 GB M5 Training controls
  const [trainMethod, setTrainMethod] = useState<TrainingMethodId>('qlora-4bit');
  const [trainSeqLen, setTrainSeqLen] = useState<number>(2048);
  const [loraRank, setLoraRank] = useState<number>(16);
  const [numTrainLayers, setNumTrainLayers] = useState<number>(Math.min(16, arch.numLayers));
  const [gradCheckpoint, setGradCheckpoint] = useState<boolean>(true);
  const [chassis, setChassis] = useState<'mbp-pro' | 'mba-air'>('mbp-pro');
  const [datasetExamples, setDatasetExamples] = useState<number>(1500);

  const effectiveNumTrainLayers = Math.min(Math.max(1, numTrainLayers), arch.numLayers);

  const audit = useMemo(() => auditArchitecture(arch), [arch]);

  const activeTrainEstimate = useMemo(
    () =>
      estimateTrainingMemory(arch, {
        method: trainMethod,
        seqLen: trainSeqLen,
        batchSize: 1,
        loraRank,
        numTrainLayers: effectiveNumTrainLayers,
        gradCheckpoint,
      }),
    [arch, trainMethod, trainSeqLen, loraRank, effectiveNumTrainLayers, gradCheckpoint]
  );

  const allTrainMatrix = useMemo(
    () =>
      TRAINING_METHODS.map((method) =>
        estimateTrainingMemory(arch, {
          method,
          seqLen: trainSeqLen,
          batchSize: 1,
          loraRank,
          numTrainLayers: effectiveNumTrainLayers,
          gradCheckpoint,
        })
      ),
    [arch, trainSeqLen, loraRank, effectiveNumTrainLayers, gradCheckpoint]
  );

  const profiles = useMemo(() => {
    return QUANT_LIST.map((q) =>
      estimateMemoryProfile(arch, q, contextTokens, batchSize, kvPrecision)
    );
  }, [arch, contextTokens, batchSize, kvPrecision]);

  const activeProfile =
    profiles.find((p) => p.quantization === arch.exportConfig.quantization) || profiles[0];

  const q4Profile32k = useMemo(
    () => estimateMemoryProfile(arch, 'Q4_K_M', 32768, 1, 2),
    [arch]
  );

  const m5ProHw = HARDWARE_PROFILES.find((h) => h.name.includes('M5 Pro 48GB')) || HARDWARE_PROFILES[3];
  const yourM5ProTok = estimateHardwareTokPerSec(arch, q4Profile32k, m5ProHw);
  const yourQ4GB = q4Profile32k.weightsBytes / (1024 * 1024 * 1024);
  const yourKv32kGB = q4Profile32k.kvCacheBytes / (1024 * 1024 * 1024);

  const kvModeLabel =
    arch.architecture === 'mamba'
      ? 'O(1) Recurrent SSM State'
      : arch.architecture === 'hybrid-deltanet'
        ? `Hybrid ${arch.hybridRatio ?? 3}:1 DeltaNet O(1) + GQA KV Cache`
        : arch.architecture === 'deepseek-mla'
          ? `MLA Latent Cache (rank ${arch.kvLoraRank || 64})`
          : arch.slidingWindow
            ? `Sliding Window (${arch.slidingWindow} tok)`
            : `GQA/MHA KV Cache (${arch.numKVHeads || arch.numHeads} KV heads)`;

  // Local vs Cloud break-even verdict grounded in 153 GB/s M5 envelope
  const cloudVerdict = useMemo(() => {
    if (trainMethod === 'full-adamw' || trainMethod === 'full-adafactor') {
      return {
        target: 'Offload to Cloud (H200 141GB / 2× A100 80GB)',
        tone: 'text-red-400',
        reason: `Full-weight retraining requires ~${activeTrainEstimate.totalPeakGB.toFixed(1)} GB, far beyond 32 GB physical RAM. Rent an H200 ($3.59–$5.29/hr) or switch locally to 4-bit QLoRA/DoRA + --grad-checkpoint.`,
      };
    }
    if (trainMethod === 'grpo-4bit' && datasetExamples > 1000) {
      return {
        target: 'Offload to Cloud (RTX 5090 / A100 80GB)',
        tone: 'text-amber-400',
        reason: `GRPO evaluates 4+ sampled rollouts per prompt; across ${datasetExamples.toLocaleString()} prompts on 153 GB/s bandwidth, an RTX 5090 (~$0.48–$1.39/hr) or A100 avoids multi-day thermal load.`,
      };
    }
    if (activeTrainEstimate.fit32GB === 'impossible' || activeTrainEstimate.fit32GB === 'swap-risk') {
      return {
        target: 'Adjust Local Config or Rent RTX 5090 / A100',
        tone: 'text-amber-400',
        reason: `Current peak (${activeTrainEstimate.totalPeakGB.toFixed(1)} GB) breaches Metal's safe working set. Enable --grad-checkpoint, reduce --num-layers to 8, or offload via mlx-tune → Unsloth CUDA.`,
      };
    }
    if (datasetExamples > 6000 || trainSeqLen >= 8192) {
      return {
        target: 'Cloud Break-Even Reached (RTX 5090 32GB / A100 80GB)',
        tone: 'text-sky-400',
        reason: `${datasetExamples.toLocaleString()} examples at ${trainSeqLen.toLocaleString()} tokens favors 11.7×–12.6× higher GDDR7/HBM bandwidth on cloud rentals. Prototype locally in mlx-tune, then swap one import line to Unsloth CUDA.`,
      };
    }
    return {
      target:
        chassis === 'mba-air'
          ? 'Stay Local on 32 GB M5 Air (Segmented 300–600 Iter Runs)'
          : 'Stay Local on 32 GB M5 Pro (MLX + Metal 4 TensorOps)',
      tone: 'text-emerald-400',
      reason:
        chassis === 'mba-air'
          ? `${activeTrainEstimate.totalPeakGB.toFixed(1)} GB fits under the 24 GB Metal cap at $0/hr. Because the Air is fanless (~68% sustained power after 5 min), train in 400-iter segments using --resume-adapter-file.`
          : `${activeTrainEstimate.totalPeakGB.toFixed(1)} GB fits cleanly in 32 GB unified memory at $0/hr with full data privacy and active fan cooling on macOS 26.2+.`,
    };
  }, [trainMethod, activeTrainEstimate, datasetExamples, trainSeqLen, chassis]);

  const verdictColor =
    activeTrainEstimate.fit32GB === 'fits-default'
      ? 'text-emerald-400'
      : activeTrainEstimate.fit32GB === 'needs-sysctl'
        ? 'text-amber-400'
        : 'text-red-400';

  const barScaleMaxGB = Math.max(32, Math.ceil(activeTrainEstimate.totalPeakGB * 1.05));
  const pct = (gb: number) => `${Math.min(100, (gb / barScaleMaxGB) * 100).toFixed(2)}%`;

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      {/* Header + Mode Switch */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            Apple Silicon M5 Memory Math, Retraining & Benchmarks
          </h1>
          <p className="text-xs text-muted-foreground mt-1">
            {viewMode === 'training'
              ? `32 GB M5 Unified Memory (153 GB/s · ~24 GB Metal wired cap · macOS 26.2+ GPU Neural Accelerators) — ${arch.name} (${formatParams(audit.paramCount)})`
              : `${kvModeLabel} · ${(activeProfile.flopsPerToken / 1e9).toFixed(3)} GFLOPs/token${activeProfile.mtpSpeedupFactor > 1 ? ` · ${activeProfile.mtpSpeedupFactor.toFixed(2)}× MTP boost` : ''}`}
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border">
          <button
            type="button"
            onClick={() => setViewMode('training')}
            className={`px-3 py-1 text-xs rounded-sm transition-colors whitespace-nowrap ${
              viewMode === 'training'
                ? 'bg-accent text-foreground font-medium'
                : 'text-muted-foreground hover:text-foreground'
            }`}
          >
            32 GB M5 Training Math & Cloud
          </button>
          <button
            type="button"
            onClick={() => setViewMode('inference')}
            className={`px-3 py-1 text-xs rounded-sm transition-colors whitespace-nowrap ${
              viewMode === 'inference'
                ? 'bg-accent text-foreground font-medium'
                : 'text-muted-foreground hover:text-foreground'
            }`}
          >
            Inference & Qwen Benchmarks
          </button>
        </div>
      </div>

      {viewMode === 'training' ? (
        <>
          {/* Interactive 32 GB M5 Retraining Memory Calculator */}
          <div className="border border-border rounded-lg bg-card p-5 space-y-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-foreground">
                  Analytical Training Memory Estimator (32 GB M5 MacBook)
                </h2>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Models frozen base weights, BF16 adapters, FP32 AdamW states, saved activations, FP32 cross-entropy logits ({arch.vocabSize.toLocaleString()} vocab), and 1.2 GB Metal workspace.
                </p>
              </div>
              <div className="text-right">
                <div className={`text-xl font-bold tabular-num ${verdictColor}`}>
                  {activeTrainEstimate.totalPeakGB.toFixed(2)} GB
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Estimated Peak Unified RAM
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-3">
              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Training Method</Label>
                <Select
                  value={trainMethod}
                  onValueChange={(v) => setTrainMethod(v as TrainingMethodId)}
                >
                  <SelectTrigger className="h-9 text-xs bg-secondary border-border">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    {TRAINING_METHODS.map((id) => (
                      <SelectItem key={id} value={id} className="text-xs">
                        {TRAINING_METHOD_META[id].label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Sequence Length</Label>
                <Select
                  value={String(trainSeqLen)}
                  onValueChange={(v) => setTrainSeqLen(Number(v))}
                >
                  <SelectTrigger className="h-9 text-xs font-mono bg-secondary border-border">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="1024" className="text-xs font-mono">1,024 tokens</SelectItem>
                    <SelectItem value="2048" className="text-xs font-mono">2,048 tokens (Recommended)</SelectItem>
                    <SelectItem value="4096" className="text-xs font-mono">4,096 tokens (Tight on 32 GB)</SelectItem>
                    <SelectItem value="8192" className="text-xs font-mono">8,192 tokens (Long Context)</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">LoRA Rank (r)</Label>
                <Select
                  value={String(loraRank)}
                  onValueChange={(v) => setLoraRank(Number(v))}
                >
                  <SelectTrigger className="h-9 text-xs font-mono bg-secondary border-border">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="8" className="text-xs font-mono">r = 8 (Minimal)</SelectItem>
                    <SelectItem value="16" className="text-xs font-mono">r = 16 (Standard)</SelectItem>
                    <SelectItem value="32" className="text-xs font-mono">r = 32 (High Capacity)</SelectItem>
                    <SelectItem value="64" className="text-xs font-mono">r = 64 (Heavy)</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">
                  Adapted Layers (--num-layers)
                </Label>
                <Select
                  value={String(effectiveNumTrainLayers)}
                  onValueChange={(v) => setNumTrainLayers(Number(v))}
                >
                  <SelectTrigger className="h-9 text-xs font-mono bg-secondary border-border">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value={String(Math.min(4, arch.numLayers))} className="text-xs font-mono">
                      4 layers (Emergency Relief)
                    </SelectItem>
                    <SelectItem value={String(Math.min(8, arch.numLayers))} className="text-xs font-mono">
                      8 layers (Memory Saver)
                    </SelectItem>
                    <SelectItem value={String(Math.min(16, arch.numLayers))} className="text-xs font-mono">
                      {Math.min(16, arch.numLayers)} layers (MLX Default)
                    </SelectItem>
                    <SelectItem value={String(arch.numLayers)} className="text-xs font-mono">
                      All {arch.numLayers} layers
                    </SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">MacBook Thermal Chassis</Label>
                <Select
                  value={chassis}
                  onValueChange={(v) => setChassis(v as 'mbp-pro' | 'mba-air')}
                >
                  <SelectTrigger className="h-9 text-xs bg-secondary border-border">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="mbp-pro" className="text-xs">14&quot; M5 MacBook Pro (Active Fan)</SelectItem>
                    <SelectItem value="mba-air" className="text-xs">M5 MacBook Air (Fanless, ~68%)</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-border/70">
              <label className="flex items-center gap-2.5 text-xs cursor-pointer">
                <Switch
                  checked={gradCheckpoint}
                  onCheckedChange={setGradCheckpoint}
                />
                <span className="text-foreground font-medium">
                  Gradient Checkpointing (<span className="font-mono text-primary">--grad-checkpoint</span>)
                </span>
                <span className="text-muted-foreground hidden sm:inline">
                  — cuts activations ~5–8× (~30% slower; mandatory above 8 GB weights)
                </span>
              </label>

              <span className="text-xs text-muted-foreground tabular-num">
                Trainable: {formatParams(activeTrainEstimate.trainableParams)} · FP32 Logits:{' '}
                {activeTrainEstimate.fp32LogitsGB.toFixed(2)} GB
              </span>
            </div>

            {/* Stacked Memory Bar vs 24 GB Default Cap & 32 GB Physical */}
            <div className="space-y-2">
              <div className="relative h-3 w-full bg-secondary rounded-full overflow-hidden flex">
                <div
                  className="bg-sky-500 h-full"
                  style={{ width: pct(activeTrainEstimate.weightsGB) }}
                  title={`Weights: ${activeTrainEstimate.weightsGB.toFixed(2)} GB`}
                />
                <div
                  className="bg-indigo-400 h-full"
                  style={{ width: pct(activeTrainEstimate.gradsAndOptGB) }}
                  title={`Grads + Opt: ${activeTrainEstimate.gradsAndOptGB.toFixed(2)} GB`}
                />
                <div
                  className="bg-amber-400 h-full"
                  style={{ width: pct(activeTrainEstimate.activationsAndLogitsGB) }}
                  title={`Acts + Logits: ${activeTrainEstimate.activationsAndLogitsGB.toFixed(2)} GB`}
                />
                <div
                  className="bg-slate-500 h-full"
                  style={{ width: pct(activeTrainEstimate.workspaceGB) }}
                  title={`Metal Workspace: ${activeTrainEstimate.workspaceGB.toFixed(2)} GB`}
                />
                {/* 24 GB default Metal wired cap marker */}
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-emerald-400"
                  style={{ left: `${(24 / barScaleMaxGB) * 100}%` }}
                  title="24 GB Default Metal Wired Cap"
                />
                {/* 32 GB Physical RAM marker */}
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-red-400"
                  style={{ left: `${(32 / barScaleMaxGB) * 100}%` }}
                  title="32 GB Physical Unified Memory"
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground tabular-num">
                <div className="flex flex-wrap items-center gap-4">
                  <span>
                    Weights: <strong className="text-sky-400">{activeTrainEstimate.weightsGB.toFixed(2)} GB</strong>
                  </span>
                  <span>
                    Grads+Opt: <strong className="text-indigo-300">{activeTrainEstimate.gradsAndOptGB.toFixed(2)} GB</strong>
                  </span>
                  <span>
                    Acts+Logits: <strong className="text-amber-300">{activeTrainEstimate.activationsAndLogitsGB.toFixed(2)} GB</strong>
                  </span>
                  <span>
                    Metal Workspace: <strong className="text-foreground/80">{activeTrainEstimate.workspaceGB.toFixed(1)} GB</strong>
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-emerald-400">24 GB Wired Cap</span>
                  <span className="text-red-400">32 GB Physical</span>
                </div>
              </div>
            </div>

            {/* Verdict + Actionable Tip */}
            <div className="border-t border-border/70 pt-3 flex flex-col gap-1.5 text-xs">
              <div className={`font-medium ${verdictColor}`}>{activeTrainEstimate.verdictText}</div>
              <div className="text-muted-foreground">
                {TRAINING_METHOD_META[trainMethod].summary}
              </div>
              {activeTrainEstimate.requiresSysctl && activeTrainEstimate.fit32GB !== 'impossible' && (
                <div className="font-mono text-[11px] text-amber-300 pt-0.5">
                  Optional runtime cap raise (resets on reboot, keep ≥6 GB for macOS): sudo sysctl iogpu.wired_limit_mb=26624
                </div>
              )}
            </div>
          </div>

          {/* All-Methods Comparison Table for Active Model */}
          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-foreground">
                Strategy Comparison Matrix for {arch.name} ({formatParams(audit.paramCount)} · seq={trainSeqLen} · {gradCheckpoint ? '--grad-checkpoint ON' : 'No Checkpointing'})
              </span>
              <span className="text-xs text-muted-foreground">
                Click any row to inspect method
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="text-left font-medium py-2.5 px-4">Method</th>
                    <th className="text-left font-medium py-2.5 px-4">M5 MLX Support</th>
                    <th className="text-right font-medium py-2.5 px-4">Weights</th>
                    <th className="text-right font-medium py-2.5 px-4">Grads + Opt</th>
                    <th className="text-right font-medium py-2.5 px-4">Acts + Logits</th>
                    <th className="text-right font-medium py-2.5 px-4">Total Peak</th>
                    <th className="text-right font-medium py-2.5 px-4">32 GB M5 Fit</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {allTrainMatrix.map((row) => {
                    const active = row.method === trainMethod;
                    const fitLabel =
                      row.fit32GB === 'fits-default'
                        ? 'Fits (<24 GB)'
                        : row.fit32GB === 'needs-sysctl'
                          ? 'Borderline (sysctl)'
                          : row.fit32GB === 'swap-risk'
                            ? 'Swap Risk'
                            : 'OOM / Impossible';
                    const fitCls =
                      row.fit32GB === 'fits-default'
                        ? 'text-emerald-400'
                        : row.fit32GB === 'needs-sysctl'
                          ? 'text-amber-400'
                          : 'text-red-400';

                    return (
                      <tr
                        key={row.method}
                        onClick={() => setTrainMethod(row.method)}
                        className={`cursor-pointer transition-colors ${
                          active ? 'bg-primary/10 text-foreground' : 'hover:bg-secondary/40'
                        }`}
                      >
                        <td className="py-2.5 px-4 font-medium">{row.label}</td>
                        <td className="py-2.5 px-4 text-muted-foreground">
                          {TRAINING_METHOD_META[row.method].mlxSupport}
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num">
                          {row.weightsGB.toFixed(2)} GB
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                          {row.gradsAndOptGB.toFixed(2)} GB
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                          {row.activationsAndLogitsGB.toFixed(2)} GB
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num font-semibold">
                          {row.totalPeakGB.toFixed(2)} GB
                        </td>
                        <td className={`py-2.5 px-4 text-right font-medium whitespace-nowrap ${fitCls}`}>
                          {fitLabel}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* M5 Die Reality: GPU Neural Accelerators vs ANE vs CPU */}
          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-foreground">
                Apple M5 Compute Block Reality (153 GB/s LPDDR5X Unified Pool)
              </span>
              <span className="text-xs text-muted-foreground">
                No &ldquo;M5 neural CPU&rdquo; — MLX trains on GPU Neural Accelerators (Metal 4 TensorOps, macOS 26.2+)
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="text-left font-medium py-2.5 px-4">Compute Block</th>
                    <th className="text-left font-medium py-2.5 px-4">M5 Specification</th>
                    <th className="text-left font-medium py-2.5 px-4">Training Role & Software Path</th>
                    <th className="text-left font-medium py-2.5 px-4">Key Bottleneck / Constraint</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {M5_COMPUTE_BLOCKS.map((blk) => (
                    <tr key={blk.block}>
                      <td className="py-2.5 px-4 font-medium text-foreground whitespace-nowrap">
                        {blk.block}
                      </td>
                      <td className="py-2.5 px-4 text-muted-foreground">{blk.specs}</td>
                      <td className="py-2.5 px-4 text-foreground/90">{blk.trainingRole}</td>
                      <td className="py-2.5 px-4 text-muted-foreground">{blk.limitation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Local M5 vs Cloud GPU Break-Even Advisor */}
          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-3">
              <span className="text-xs font-semibold text-foreground">
                Local 32 GB M5 vs. Cloud GPU Break-Even Advisor
              </span>
              <div className="flex items-center gap-3 w-full sm:w-72">
                <span className="text-[11px] text-muted-foreground whitespace-nowrap">
                  Dataset: <strong className="tabular-num text-foreground">{datasetExamples.toLocaleString()}</strong> rows
                </span>
                <Slider
                  value={[datasetExamples]}
                  min={200}
                  max={25000}
                  step={200}
                  onValueChange={(v) => setDatasetExamples(Array.isArray(v) ? v[0] : v)}
                />
              </div>
            </div>

            <div className="px-4 py-3 border-b border-border/70 bg-background/40 space-y-1 text-xs">
              <div className={`font-semibold ${cloudVerdict.tone}`}>
                Recommendation: {cloudVerdict.target}
              </div>
              <p className="text-muted-foreground leading-relaxed">{cloudVerdict.reason}</p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="text-left font-medium py-2.5 px-4">Hardware Tier</th>
                    <th className="text-right font-medium py-2.5 px-4">Memory</th>
                    <th className="text-right font-medium py-2.5 px-4">Bandwidth</th>
                    <th className="text-right font-medium py-2.5 px-4">2026 Rate</th>
                    <th className="text-left font-medium py-2.5 px-4">Optimal Workload Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {CLOUD_GPU_BENCHMARKS.map((gpu) => (
                    <tr key={gpu.name} className={gpu.name.includes('Local') ? 'bg-primary/5' : ''}>
                      <td className="py-2.5 px-4 font-medium text-foreground whitespace-nowrap">
                        {gpu.name}
                      </td>
                      <td className="py-2.5 px-4 text-right tabular-num">{gpu.vramGB} GB</td>
                      <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                        {gpu.bandwidthGBs.toLocaleString()} GB/s ({gpu.bwMultipleVsM5})
                      </td>
                      <td className="py-2.5 px-4 text-right tabular-num text-foreground whitespace-nowrap">
                        {gpu.hourlyRate}
                      </td>
                      <td className="py-2.5 px-4 text-muted-foreground">{gpu.bestRole}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <>
          {/* Inference Mode: Qwen 2.5 (Low Bar) vs Active Model vs Qwen 3.5 (High Bar) */}
          <div className="flex flex-wrap items-center justify-end gap-2">
            <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border">
              {[
                { label: 'FP16 KV', bytes: 2 },
                { label: 'Q8 KV', bytes: 1 },
                { label: 'Q4 KV', bytes: 0.5 },
              ].map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setKvPrecision(opt.bytes)}
                  className={`px-2.5 py-1 text-xs rounded-sm transition-colors whitespace-nowrap ${
                    kvPrecision === opt.bytes
                      ? 'bg-accent text-foreground font-medium'
                      : 'text-muted-foreground hover:text-foreground'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-foreground">
                M5 Target Bar Comparison (Q4_K_M @ 32K Context, Apple M5 Pro 48GB)
              </span>
              <span
                className={`text-xs font-medium ${
                  q4Profile32k.inM5SweetSpot ? 'text-emerald-400' : 'text-muted-foreground'
                }`}
              >
                {q4Profile32k.inM5SweetSpot
                  ? `Inside 10–15 GB M5 Sweet Spot (${yourQ4GB.toFixed(2)} GB)`
                  : `Current Q4_K_M Footprint: ${yourQ4GB.toFixed(2)} GB (Target: 10–15 GB)`}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="text-left font-medium py-2.5 px-4">Model / Reference</th>
                    <th className="text-right font-medium py-2.5 px-4">Total / Active</th>
                    <th className="text-right font-medium py-2.5 px-4">Q4_K_M Size</th>
                    <th className="text-right font-medium py-2.5 px-4">32K KV Cache</th>
                    <th className="text-right font-medium py-2.5 px-4">Est. M5 Pro Speed</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {REFERENCE_BARS.map((ref) => (
                    <tr key={ref.id} className="text-muted-foreground">
                      <td className="py-2.5 px-4">
                        <div className="font-medium text-foreground/85">
                          {ref.name}{' '}
                          <span className="text-[11px] text-muted-foreground">({ref.role})</span>
                        </div>
                        <div className="text-[11px]">{ref.architectureSummary}</div>
                      </td>
                      <td className="py-2.5 px-4 text-right tabular-num">
                        {ref.totalParamsB.toFixed(1)}B / {ref.activeParamsB.toFixed(1)}B
                      </td>
                      <td className="py-2.5 px-4 text-right tabular-num">{ref.q4SizeGB.toFixed(1)} GB</td>
                      <td className="py-2.5 px-4 text-right tabular-num">{ref.kvCache32kGB.toFixed(2)} GB</td>
                      <td className="py-2.5 px-4 text-right tabular-num">~{ref.m5ProTokPerSec.toFixed(0)} tok/s</td>
                    </tr>
                  ))}
                  <tr className="bg-primary/10 text-foreground">
                    <td className="py-2.5 px-4">
                      <div className="font-semibold text-foreground">{arch.name} (Active Design)</div>
                      <div className="text-[11px] text-muted-foreground">
                        {audit.effectiveVirtualLayers}L virtual · {arch.architecture} ·{' '}
                        {arch.mtpHeads ? `${arch.mtpHeads} MTP heads` : 'No MTP'}
                      </div>
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num font-medium">
                      {formatParams(audit.paramCount)} / {formatParams(audit.activeParamCount)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num font-semibold text-primary">
                      {yourQ4GB >= 0.1 ? `${yourQ4GB.toFixed(2)} GB` : formatBytes(q4Profile32k.weightsBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num">
                      {yourKv32kGB >= 0.01 ? `${yourKv32kGB.toFixed(2)} GB` : formatBytes(q4Profile32k.kvCacheBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num font-semibold text-emerald-400">
                      ~{yourM5ProTok >= 100 ? Math.round(yourM5ProTok) : yourM5ProTok.toFixed(1)} tok/s
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 bg-card border border-border rounded-lg p-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <Label className="text-xs text-muted-foreground">Active Context Window</Label>
                <span className="tabular-num text-xs text-primary font-medium">
                  {contextTokens.toLocaleString()} tokens
                </span>
              </div>
              <Slider
                value={[contextTokens]}
                min={256}
                max={Math.max(4096, Math.min(arch.maxPositionEmbeddings, 131072))}
                step={256}
                onValueChange={(v) => setContextTokens(Array.isArray(v) ? v[0] : v)}
              />
            </div>

            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <Label className="text-xs text-muted-foreground">Concurrent Batch Size</Label>
                <span className="tabular-num text-xs text-primary font-medium">
                  {batchSize} {batchSize === 1 ? 'stream' : 'streams'}
                </span>
              </div>
              <Slider
                value={[batchSize]}
                min={1}
                max={32}
                step={1}
                onValueChange={(v) => setBatchSize(Array.isArray(v) ? v[0] : v)}
              />
            </div>
          </div>

          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
              <span className="text-xs font-semibold text-foreground">
                Quantization Comparison Matrix
              </span>
              <span className="text-xs text-muted-foreground">
                Click any row to apply quantization profile
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="text-left font-medium py-2.5 px-4">Profile</th>
                    <th className="text-right font-medium py-2.5 px-4">Weights</th>
                    <th className="text-right font-medium py-2.5 px-4">KV / State Cache</th>
                    <th className="text-right font-medium py-2.5 px-4">Activations + Overhead</th>
                    <th className="text-right font-medium py-2.5 px-4">Total Unified RAM / VRAM</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60">
                  {profiles.map((row) => {
                    const isActive = row.quantization === arch.exportConfig.quantization;
                    return (
                      <tr
                        key={row.quantization}
                        onClick={() => onSelectQuantization(row.quantization)}
                        className={`cursor-pointer transition-colors ${
                          isActive ? 'bg-primary/10 text-foreground' : 'hover:bg-secondary/50'
                        }`}
                      >
                        <td className="py-2.5 px-4 font-mono font-medium">
                          {row.quantization}
                          {isActive && (
                            <span className="ml-2 font-sans text-[11px] text-primary">Selected</span>
                          )}
                          {row.inM5SweetSpot && (
                            <span className="ml-2 font-sans text-[11px] text-emerald-400">
                              10–15 GB M5 Target
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num">
                          {formatBytes(row.weightsBytes)}
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                          {formatBytes(row.kvCacheBytes)}
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                          {formatBytes(row.activationsBytes + row.overheadBytes)}
                        </td>
                        <td className="py-2.5 px-4 text-right tabular-num font-semibold">
                          {formatBytes(row.totalBytes)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
              <span className="text-xs font-semibold text-foreground">
                Apple Silicon M5 & GPU Target Fit ({activeProfile.quantization})
              </span>
              <span className="text-xs text-muted-foreground tabular-num">
                Total required: {formatBytes(activeProfile.totalBytes)}
              </span>
            </div>

            <div className="divide-y divide-border/60">
              {HARDWARE_PROFILES.map((hw) => {
                const vramBytes = hw.vramGB * 1024 * 1024 * 1024;
                const utilization = Math.min(100, (activeProfile.totalBytes / vramBytes) * 100);
                const fits = activeProfile.totalBytes <= vramBytes;
                const estTokPerSec = estimateHardwareTokPerSec(arch, activeProfile, hw);

                return (
                  <div
                    key={hw.name}
                    className="px-4 py-3 grid grid-cols-1 md:grid-cols-[1.4fr_1fr_115px_80px] gap-3 items-center text-xs"
                  >
                    <div>
                      <div className="font-medium text-foreground">{hw.name}</div>
                      <div className="text-[11px] text-muted-foreground">
                        {hw.tier} · {hw.vramGB} GB wired cap · {hw.bandwidthGBs} GB/s
                      </div>
                    </div>
                    <div className="space-y-1">
                      <div className="h-1.5 w-full bg-secondary rounded-full overflow-hidden">
                        <div
                          className={`h-full ${
                            !fits
                              ? 'bg-red-500'
                              : utilization > 82
                                ? 'bg-amber-500'
                                : 'bg-emerald-500'
                          }`}
                          style={{ width: `${Math.max(2, utilization)}%` }}
                        />
                      </div>
                      <div className="text-[11px] text-muted-foreground tabular-num">
                        {utilization.toFixed(1)}% wired budget
                      </div>
                    </div>
                    <div className="text-right tabular-num text-foreground">
                      ~{estTokPerSec >= 100 ? Math.round(estTokPerSec) : estTokPerSec.toFixed(1)} tok/s
                    </div>
                    <div
                      className={`text-right font-medium ${
                        fits ? 'text-emerald-400' : 'text-red-400'
                      }`}
                    >
                      {fits ? 'Fits' : 'Exceeds'}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
