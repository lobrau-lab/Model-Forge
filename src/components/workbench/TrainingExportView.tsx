import React, { useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  Download,
  FolderArchive,
  Gpu,
  Layers,
  Sliders,
  Sparkles,
} from 'lucide-react';
import {
  formatBenchmarksToJsonl,
  generatePruneVocabPy,
  generateRunTrainPy,
  generateTrainConfigYaml,
} from '@/lib/workbench/generators';
import {
  AuditedSample,
  BaseModelSpec,
  BenchmarkPrompt,
  HardwarePreset,
  ProgrammingLanguage,
  PruneEstimation,
  SpecializationMode,
  TrainingConfig,
  TrainingMethod,
  VocabScriptFilter,
} from '@/lib/workbench/types';

interface TrainingExportViewProps {
  mode: SpecializationMode;
  baseModel: BaseModelSpec;
  scriptFilters: VocabScriptFilter;
  selectedLanguages: ProgrammingLanguage[];
  hybridCodeWeight: number;
  estimation: PruneEstimation;
  config: TrainingConfig;
  onConfigChange: (patch: Partial<TrainingConfig>) => void;
  samples: AuditedSample[];
  benchmarks: BenchmarkPrompt[];
  onExportBundle: () => Promise<void>;
  isExporting: boolean;
}

type PreviewFile = 'train_config.yaml' | 'run_train.py' | 'prune_vocab.py' | 'benchmark_prompts.jsonl';

const METHODS: Array<{ id: TrainingMethod; label: string; desc: string }> = [
  { id: 'lora', label: 'LoRA', desc: 'BF16 base + trainable low-rank adapters' },
  { id: 'qlora', label: 'QLoRA', desc: '4-bit NF4/MXFP4 base + BF16 adapters' },
  { id: 'full_sft', label: 'Full SFT', desc: 'All weights updated (high VRAM)' },
  { id: 'dpo', label: 'DPO', desc: 'Direct Preference Optimization alignment' },
];

export const TrainingExportView: React.FC<TrainingExportViewProps> = ({
  mode,
  baseModel,
  scriptFilters,
  selectedLanguages,
  hybridCodeWeight,
  estimation,
  config,
  onConfigChange,
  samples,
  benchmarks,
  onExportBundle,
  isExporting,
}) => {
  const [previewTab, setPreviewTab] = useState<PreviewFile>('train_config.yaml');
  const [copied, setCopied] = useState(false);

  const trainYaml = useMemo(
    () =>
      generateTrainConfigYaml(
        config,
        baseModel,
        mode,
        selectedLanguages,
        hybridCodeWeight,
        estimation
      ),
    [config, baseModel, mode, selectedLanguages, hybridCodeWeight, estimation]
  );

  const runTrainPy = useMemo(
    () => generateRunTrainPy(config, baseModel, mode),
    [config, baseModel, mode]
  );

  const prunePy = useMemo(
    () => generatePruneVocabPy(baseModel, scriptFilters, mode),
    [baseModel, scriptFilters, mode]
  );

  const benchJsonl = useMemo(() => formatBenchmarksToJsonl(benchmarks), [benchmarks]);

  const activeCode =
    previewTab === 'train_config.yaml'
      ? trainYaml
      : previewTab === 'run_train.py'
        ? runTrainPy
        : previewTab === 'prune_vocab.py'
          ? prunePy
          : benchJsonl;

  const passedTrainCount = samples.filter((s) => s.auditPassed && s.split === 'train').length;
  const passedEvalCount = samples.filter((s) => s.auditPassed && s.split === 'eval').length;

  const handleHardwareSelect = (hw: HardwarePreset) => {
    if (hw === 'mlx') {
      onConfigChange({
        hardware: 'mlx',
        method: config.method === 'full_sft' ? 'qlora' : config.method,
        gradCheckpoint: true,
        maskPrompt: true,
        batchSize: 2,
      });
    } else {
      onConfigChange({
        hardware: 'cuda',
        batchSize: 4,
      });
    }
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(activeCode);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const needsReallocationSync =
    config.loraRank !== estimation.recommendedLoraRank ||
    config.maxSeqLen !== estimation.recommendedMaxSeqLen;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-wider text-blue-400 mb-1">
            Local Execution & Packaging · Zero Cloud Lock-In
          </p>
          <h1 className="text-xl font-semibold text-foreground tracking-tight">
            Training Configurator & Local Export Bundle
          </h1>
          <p className="text-xs text-muted-foreground mt-1 max-w-2xl">
            Target NVIDIA CUDA / PyTorch or Apple Silicon MLX, tune fine-tuning hyperparameters, and download a complete runnable archive.
          </p>
        </div>

        <button
          type="button"
          onClick={onExportBundle}
          disabled={isExporting}
          className="px-4 py-2 rounded-md bg-primary hover:bg-blue-600 text-xs font-medium text-white flex items-center gap-2 cursor-pointer shrink-0 disabled:opacity-60 transition-colors"
        >
          <Download className="w-4 h-4" />
          {isExporting ? 'Bundling Archive...' : 'Export Local Bundle (.zip)'}
        </button>
      </div>

      {/* Reallocation Suggestion Banner */}
      {needsReallocationSync && (
        <div className="bg-[#131D2E] border border-blue-500/35 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 text-xs">
            <Sparkles className="w-4 h-4 text-blue-400 shrink-0" />
            <span className="text-foreground">
              Vocabulary pruning freed{' '}
              <strong className="font-mono text-emerald-400">
                +{estimation.totalTrainingVramFreedGb.toFixed(2)} GB
              </strong>
              . Upgrade training config to{' '}
              <strong className="font-mono text-blue-300">
                r={estimation.recommendedLoraRank}
              </strong>
              ,{' '}
              <strong className="font-mono text-blue-300">
                alpha={estimation.recommendedLoraAlpha}
              </strong>
              ,{' '}
              <strong className="font-mono text-blue-300">
                seq={estimation.recommendedMaxSeqLen}
              </strong>
              ?
            </span>
          </div>
          <button
            type="button"
            onClick={() =>
              onConfigChange({
                loraRank: estimation.recommendedLoraRank,
                loraAlpha: estimation.recommendedLoraAlpha,
                maxSeqLen: estimation.recommendedMaxSeqLen,
              })
            }
            className="px-3 py-1.5 rounded-md bg-primary hover:bg-blue-600 text-xs font-medium text-white cursor-pointer"
          >
            Apply Pruner Budget
          </button>
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Left: Hardware, Method, Hyperparameters */}
        <div className="xl:col-span-6 space-y-5">
          {/* Hardware Presets */}
          <div className="bg-card border border-border rounded-lg p-5 space-y-3">
            <div className="flex items-center gap-2 border-b border-border pb-3">
              <Cpu className="w-4 h-4 text-blue-400" />
              <h2 className="text-sm font-semibold text-foreground">Hardware Preset</h2>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => handleHardwareSelect('mlx')}
                className={`text-left p-3.5 rounded-lg border cursor-pointer transition-colors ${
                  config.hardware === 'mlx'
                    ? 'bg-[#141C2B] border-primary ring-1 ring-primary/40'
                    : 'bg-secondary/40 border-border hover:border-[#34435E]'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-foreground">Apple Silicon MLX</span>
                  <Cpu className="w-4 h-4 text-blue-400" />
                </div>
                <p className="text-[11px] text-muted-foreground mt-1 leading-relaxed">
                  Native unified memory via <code className="text-foreground">mlx_lm.lora</code>, Metal 4 TensorOps (macOS 26.2+), <code className="text-foreground">--grad-checkpoint</code>.
                </p>
              </button>

              <button
                type="button"
                onClick={() => handleHardwareSelect('cuda')}
                className={`text-left p-3.5 rounded-lg border cursor-pointer transition-colors ${
                  config.hardware === 'cuda'
                    ? 'bg-[#141C2B] border-primary ring-1 ring-primary/40'
                    : 'bg-secondary/40 border-border hover:border-[#34435E]'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-foreground">NVIDIA CUDA / PyTorch</span>
                  <Gpu className="w-4 h-4 text-emerald-400" />
                </div>
                <p className="text-[11px] text-muted-foreground mt-1 leading-relaxed">
                  BF16 / NF4 QLoRA via <code className="text-foreground">transformers</code>, <code className="text-foreground">peft</code>, <code className="text-foreground">trl</code>, and <code className="text-foreground">bitsandbytes</code>.
                </p>
              </button>
            </div>
          </div>

          {/* Training Method */}
          <div className="bg-card border border-border rounded-lg p-5 space-y-3">
            <div className="flex items-center gap-2 border-b border-border pb-3">
              <Layers className="w-4 h-4 text-blue-400" />
              <h2 className="text-sm font-semibold text-foreground">Training Method</h2>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {METHODS.map((m) => {
                const active = config.method === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onConfigChange({ method: m.id })}
                    className={`p-3 rounded-md border text-left cursor-pointer transition-colors ${
                      active
                        ? 'bg-primary/15 border-primary text-foreground'
                        : 'bg-secondary/40 border-border text-muted-foreground hover:border-[#34435E]'
                    }`}
                  >
                    <div className="text-xs font-mono font-semibold text-foreground">{m.label}</div>
                    <div className="text-[10px] text-muted-foreground mt-1 leading-snug">
                      {m.desc}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Hyperparameters */}
          <div className="bg-card border border-border rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-border pb-3">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-blue-400" />
                <h2 className="text-sm font-semibold text-foreground">Hyperparameter Controls</h2>
              </div>
              <span className="text-[11px] font-mono text-muted-foreground tabular-num">
                Eff. Batch = {config.batchSize * config.gradAccumSteps}
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3.5">
              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">Learning Rate</label>
                <select
                  value={String(config.learningRate)}
                  onChange={(e) => onConfigChange({ learningRate: Number(e.target.value) })}
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground"
                >
                  <option value="0.00002">2e-5 (Full SFT / DPO)</option>
                  <option value="0.00005">5e-5 (Conservative)</option>
                  <option value="0.0001">1e-4 (LoRA Std)</option>
                  <option value="0.00015">1.5e-4 (QLoRA Rec)</option>
                  <option value="0.0002">2e-4 (Fast LoRA)</option>
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">Micro Batch Size</label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={config.batchSize}
                  onChange={(e) =>
                    onConfigChange({ batchSize: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono tabular-num text-foreground"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">Grad Accum Steps</label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={config.gradAccumSteps}
                  onChange={(e) =>
                    onConfigChange({ gradAccumSteps: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono tabular-num text-foreground"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">Max Sequence Length</label>
                <select
                  value={config.maxSeqLen}
                  onChange={(e) => onConfigChange({ maxSeqLen: Number(e.target.value) })}
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground"
                >
                  {[2048, 4096, 6144, 8192, 12288, 16384].map((seq) => (
                    <option key={seq} value={seq}>
                      {seq.toLocaleString()} tokens
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={config.epochs}
                  onChange={(e) =>
                    onConfigChange({ epochs: Math.max(1, Math.min(20, Number(e.target.value) || 1)) })
                  }
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono tabular-num text-foreground"
                />
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">LoRA Rank (r)</label>
                <select
                  value={config.loraRank}
                  disabled={config.method === 'full_sft'}
                  onChange={(e) => {
                    const r = Number(e.target.value);
                    onConfigChange({ loraRank: r, loraAlpha: r * 2 });
                  }}
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground disabled:opacity-50"
                >
                  {[8, 16, 24, 32, 64, 128].map((r) => (
                    <option key={r} value={r}>
                      r = {r}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">lora_alpha</label>
                <input
                  type="number"
                  min={8}
                  max={512}
                  disabled={config.method === 'full_sft'}
                  value={config.loraAlpha}
                  onChange={(e) =>
                    onConfigChange({ loraAlpha: Math.max(8, Number(e.target.value) || 16) })
                  }
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono tabular-num text-foreground disabled:opacity-50"
                />
              </div>

              <div className="space-y-1 col-span-2">
                <label className="text-[11px] text-muted-foreground">Output Checkpoint Path</label>
                <input
                  type="text"
                  value={config.outputDir}
                  onChange={(e) => onConfigChange({ outputDir: e.target.value })}
                  className="w-full bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground"
                />
              </div>
            </div>

            <div className="flex flex-wrap gap-5 pt-2 border-t border-border text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.gradCheckpoint}
                  onChange={(e) => onConfigChange({ gradCheckpoint: e.target.checked })}
                  className="accent-blue-500 cursor-pointer"
                />
                <span>Gradient Checkpointing (--grad-checkpoint)</span>
              </label>

              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={config.maskPrompt}
                  onChange={(e) => onConfigChange({ maskPrompt: e.target.checked })}
                  className="accent-blue-500 cursor-pointer"
                />
                <span>Mask Prompt Loss (--mask-prompt)</span>
              </label>
            </div>
          </div>
        </div>

        {/* Right: Export Manifest & Live Tabbed Artifact Preview */}
        <div className="xl:col-span-6 space-y-5">
          {/* Bundle Manifest Card */}
          <div className="bg-card border border-border rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-border pb-3">
              <div className="flex items-center gap-2">
                <FolderArchive className="w-4 h-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-foreground">
                  One-Click Local Export Bundle Manifest
                </h2>
              </div>
              <span className="text-[11px] font-mono text-emerald-400">6 core files + README</span>
            </div>

            <div className="divide-y divide-border/60 text-xs">
              {[
                {
                  file: 'train.jsonl & eval.jsonl',
                  detail: `Verified strict-English dataset (${passedTrainCount} train / ${passedEvalCount} eval)`,
                },
                {
                  file: 'prune_vocab.py',
                  detail: `Prunes ${estimation.removedTokens.toLocaleString()} non-English tokens from ${baseModel.name}`,
                },
                {
                  file: 'train_config.yaml',
                  detail: `${config.hardware.toUpperCase()} · ${config.method.toUpperCase()} · r=${config.loraRank} · seq=${config.maxSeqLen}`,
                },
                {
                  file: 'run_train.py',
                  detail:
                    config.hardware === 'mlx'
                      ? 'Apple Silicon MLX runner (mlx_lm.lora + Metal 4 TensorOps)'
                      : 'NVIDIA CUDA runner (transformers + peft + trl SFTTrainer)',
                },
                {
                  file: 'benchmark_prompts.jsonl',
                  detail: `${benchmarks.length} domain-locked evaluation prompts & grading rubrics`,
                },
              ].map((item) => (
                <div key={item.file} className="py-2 flex items-center justify-between gap-3">
                  <span className="font-mono text-foreground font-medium">{item.file}</span>
                  <span className="text-[11px] text-muted-foreground text-right">{item.detail}</span>
                </div>
              ))}
            </div>

            <button
              type="button"
              onClick={onExportBundle}
              disabled={isExporting}
              className="w-full py-2.5 px-4 rounded-md bg-primary hover:bg-blue-600 text-xs font-medium text-white flex items-center justify-center gap-2 cursor-pointer disabled:opacity-60 transition-colors"
            >
              <Download className="w-4 h-4" />
              {isExporting
                ? 'Building Bundle...'
                : `Download llm-specialist-${mode}-${baseModel.id}.zip`}
            </button>
          </div>

          {/* Live File Previewer */}
          <div className="bg-card border border-border rounded-lg overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2.5 border-b border-border bg-secondary/40">
              <div className="flex items-center gap-1 overflow-x-auto">
                {(
                  [
                    'train_config.yaml',
                    'run_train.py',
                    'prune_vocab.py',
                    'benchmark_prompts.jsonl',
                  ] as const
                ).map((file) => (
                  <button
                    key={file}
                    type="button"
                    onClick={() => setPreviewTab(file)}
                    className={`px-2.5 py-1 rounded text-[11px] font-mono cursor-pointer transition-colors ${
                      previewTab === file
                        ? 'bg-primary text-white'
                        : 'text-muted-foreground hover:text-foreground hover:bg-secondary'
                    }`}
                  >
                    {file}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={handleCopy}
                className="px-2.5 py-1 rounded bg-secondary hover:bg-accent border border-border text-[11px] text-foreground flex items-center gap-1.5 cursor-pointer shrink-0"
              >
                {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
            </div>

            <pre className="p-4 bg-[#090C11] text-[11px] font-mono text-slate-300 overflow-x-auto max-h-[420px] custom-scrollbar leading-relaxed">
              {activeCode}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
};
