import React, { useMemo, useRef, useState } from 'react';
import {
  Plug,
  Play,
  Square,
  Download,
  FileCode2,
  FileJson,
  CheckCircle2,
  AlertTriangle,
  Sparkles,
  ArrowRight,
  Cpu,
  Layers,
  Loader2,
  Trash2,
  Copy,
  Check,
  Terminal,
} from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import {
  DistillationSample,
  GrowthStageSpec,
  InferenceServerConfig,
  ModelArchitecture,
  ServerProviderType,
  TensorInfo,
} from '@/lib/forge/types';
import { PRESET_CATALOG } from '@/lib/forge/presets';
import {
  discoverServerModels,
  queryTeacherCompletion,
  SERVER_PROVIDER_PRESETS,
} from '@/lib/forge/inferenceClient';
import {
  buildDryRunSample,
  buildGrowthSequence,
  executeFunctionPreservingGrowth,
  exportDistillationJsonl,
  generateM5GrowthPythonScript,
  generateM5MlxPlaybook,
  generateMlxTuneScript,
  LiveWeightGrowthReport,
} from '@/lib/forge/growth';
import { estimateTrainingMemory, formatBytes, formatParams } from '@/lib/forge/memory';
import { auditArchitecture } from '@/lib/forge/generator';

interface GrowTrainStudioProps {
  arch: ModelArchitecture;
  generatedTensors: TensorInfo[] | null;
  onApplyArchitecture: (next: ModelArchitecture) => void;
  onReplaceTensors: (nextTensors: TensorInfo[], logMsg: string) => void;
  onLog: (msg: string, type?: 'info' | 'success' | 'error') => void;
}

export function GrowTrainStudio({
  arch,
  generatedTensors,
  onApplyArchitecture,
  onReplaceTensors,
  onLog,
}: GrowTrainStudioProps) {
  const [serverConfig, setServerConfig] = useState<InferenceServerConfig>({
    provider: 'mlx-lm',
    baseUrl: SERVER_PROVIDER_PRESETS['mlx-lm'].defaultUrl,
    apiKey: '',
    teacherModel: SERVER_PROVIDER_PRESETS['mlx-lm'].defaultTeacher,
    temperature: 0.6,
    maxTokens: 512,
    requestLogprobs: true,
  });

  const [connState, setConnState] = useState<{
    status: 'idle' | 'testing' | 'connected' | 'error';
    models: string[];
    latencyMs?: number;
    error?: string;
  }>({ status: 'idle', models: [] });

  const [samples, setSamples] = useState<DistillationSample[]>([]);
  const [completedStages, setCompletedStages] = useState<Record<string, boolean>>({});
  const [runningStageId, setRunningStageId] = useState<string | null>(null);
  const [isSequenceRunning, setIsSequenceRunning] = useState(false);
  const [weightGrowthReport, setWeightGrowthReport] = useState<LiveWeightGrowthReport | null>(null);
  const [customPrompt, setCustomPrompt] = useState('');
  const abortRef = useRef<AbortController | null>(null);

  // Local 32 GB M5 MLX Execution Playbook controls
  const [mlxFineTuneType, setMlxFineTuneType] = useState<'lora' | 'dora'>('dora');
  const [mlxQuantBits, setMlxQuantBits] = useState<4 | 8 | 16>(4);
  const [mlxNumLayers, setMlxNumLayers] = useState<number>(16);
  const [mlxSeqLen, setMlxSeqLen] = useState<number>(2048);
  const [mlxChassis, setMlxChassis] = useState<'mbp-pro' | 'mba-air'>('mbp-pro');
  const [copiedPlaybook, setCopiedPlaybook] = useState(false);

  const stages = useMemo(() => buildGrowthSequence(arch), [arch]);
  const m5Presets = useMemo(
    () => Object.entries(PRESET_CATALOG).filter(([, p]) => p.group === 'M5 Frontier (10–15 GB)'),
    []
  );

  const mlxMemoryEst = useMemo(() => {
    const method =
      mlxQuantBits === 16
        ? 'lora-bf16'
        : mlxQuantBits === 8
          ? 'qlora-8bit'
          : mlxFineTuneType === 'dora'
            ? 'dora-4bit'
            : 'qlora-4bit';
    return estimateTrainingMemory(arch, {
      method,
      seqLen: mlxSeqLen,
      batchSize: 1,
      loraRank: 16,
      numTrainLayers: Math.min(mlxNumLayers, arch.numLayers),
      gradCheckpoint: true,
    });
  }, [arch, mlxFineTuneType, mlxQuantBits, mlxNumLayers, mlxSeqLen]);

  const mlxPlaybookText = useMemo(
    () =>
      generateM5MlxPlaybook(arch, {
        fineTuneType: mlxFineTuneType,
        quantBits: mlxQuantBits,
        numLayers: Math.min(mlxNumLayers, arch.numLayers),
        gradAccumSteps: 8,
        iters: 600,
        maxSeqLen: mlxSeqLen,
        chassis: mlxChassis,
        includeSysctlHint: mlxMemoryEst.requiresSysctl,
      }),
    [arch, mlxFineTuneType, mlxQuantBits, mlxNumLayers, mlxSeqLen, mlxChassis, mlxMemoryEst.requiresSysctl]
  );

  const handleCopyPlaybook = async () => {
    try {
      await navigator.clipboard.writeText(mlxPlaybookText);
      setCopiedPlaybook(true);
      setTimeout(() => setCopiedPlaybook(false), 1600);
      toast.success('Copied native M5 MLX playbook commands');
    } catch {
      toast.error('Clipboard copy unavailable');
    }
  };

  const handleDownloadMlxTune = () => {
    const script = generateMlxTuneScript(arch, {
      fineTuneType: mlxFineTuneType,
      quantBits: mlxQuantBits,
      numLayers: Math.min(mlxNumLayers, arch.numLayers),
      gradAccumSteps: 8,
      iters: 600,
      maxSeqLen: mlxSeqLen,
      chassis: mlxChassis,
      includeSysctlHint: mlxMemoryEst.requiresSysctl,
    });
    downloadText(`${arch.name}-mlx-tune-unsloth.py`, script, 'text/x-python');
    toast.success('Exported portable mlx-tune / Unsloth script');
  };

  const handleProviderChange = (provider: ServerProviderType) => {
    const preset = SERVER_PROVIDER_PRESETS[provider];
    setServerConfig((prev) => ({
      ...prev,
      provider,
      baseUrl: preset.defaultUrl,
      teacherModel: preset.defaultTeacher,
    }));
    setConnState({ status: 'idle', models: [] });
  };

  const handleTestConnection = async () => {
    setConnState({ status: 'testing', models: [] });
    const result = await discoverServerModels(serverConfig);
    if (result.connected) {
      setConnState({
        status: 'connected',
        models: result.models,
        latencyMs: result.latencyMs,
      });
      if (result.models.length > 0 && !result.models.includes(serverConfig.teacherModel)) {
        setServerConfig((prev) => ({ ...prev, teacherModel: result.models[0] }));
      }
      onLog(
        `Connected to Universal Inference Server (${serverConfig.baseUrl}) — ${result.models.length} model(s) discovered in ${result.latencyMs}ms.`,
        'success'
      );
      toast.success(`Connected (${result.models.length} models found)`);
    } else {
      setConnState({
        status: 'error',
        models: [],
        latencyMs: result.latencyMs,
        error: result.error,
      });
      onLog(`Inference server connection failed: ${result.error}`, 'error');
      toast.error('Server unreachable — check URL and CORS flags');
    }
  };

  const executeSingleStage = async (stage: GrowthStageSpec, signal: AbortSignal) => {
    setRunningStageId(stage.id);
    onLog(`Running Stage ${stage.index}: ${stage.title}...`);

    const promptQueue = [...stage.prompts];
    if (customPrompt.trim() && stage.index === 2) {
      promptQueue.unshift({ domain: 'Custom User Prompt', prompt: customPrompt.trim() });
    }

    for (const item of promptQueue) {
      if (signal.aborted) break;

      if (connState.status === 'connected') {
        try {
          const res = await queryTeacherCompletion(
            serverConfig,
            item.prompt,
            `You are a frontier teacher model distilling knowledge into ${stage.targetArch.name} during ${stage.operation}. Provide step-by-step reasoning inside <think>...</think> tags followed by a rigorous, verifiable final answer.`,
            signal
          );
          const sample: DistillationSample = {
            id: `live_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
            stageId: stage.id,
            domain: item.domain,
            prompt: item.prompt,
            teacherResponse: res.content,
            reasoningTrace: res.reasoningTrace,
            teacherModel: serverConfig.teacherModel,
            tokensGenerated: res.tokensGenerated,
            latencyMs: res.latencyMs,
            topLogprobsCaptured: res.topLogprobsCaptured,
            source: 'live-server',
            createdAt: new Date().toISOString(),
          };
          setSamples((prev) => [sample, ...prev]);
          onLog(
            `[Live KD] ${item.domain}: ${res.tokensGenerated} tok in ${res.latencyMs}ms${res.topLogprobsCaptured ? ' (top-5 logprobs)' : ''}`,
            'success'
          );
        } catch (err) {
          if (signal.aborted) break;
          const msg = err instanceof Error ? err.message : 'Teacher request failed';
          onLog(`Live teacher query error (${item.domain}): ${msg}`, 'error');
          toast.error(`Teacher query failed: ${msg}`);
          throw err;
        }
      } else {
        // Offline dry-run mode
        await new Promise((r) => setTimeout(r, 220));
        if (signal.aborted) break;
        const dry = buildDryRunSample(stage, item, serverConfig.teacherModel);
        setSamples((prev) => [dry, ...prev]);
        onLog(`[Dry-Run] Stage ${stage.index} scaffold generated for ${item.domain}`, 'info');
      }
    }

    if (!signal.aborted) {
      setCompletedStages((prev) => ({ ...prev, [stage.id]: true }));
      onLog(`Completed Stage ${stage.index}: ${stage.title}`, 'success');
    }
    setRunningStageId(null);
  };

  const handleRunFullSequence = async () => {
    const controller = new AbortController();
    abortRef.current = controller;
    setIsSequenceRunning(true);
    setCompletedStages({});

    try {
      for (const stage of stages) {
        if (controller.signal.aborted) break;
        await executeSingleStage(stage, controller.signal);
      }
      if (!controller.signal.aborted) {
        toast.success(
          connState.status === 'connected'
            ? '6-stage live teacher-student growth sequence completed'
            : '6-stage dry-run sequence completed — connect a live server for real teacher tokens'
        );
      }
    } catch {
      // handled per-stage
    } finally {
      setIsSequenceRunning(false);
      setRunningStageId(null);
      abortRef.current = null;
    }
  };

  const handleRunSingleStage = async (stage: GrowthStageSpec) => {
    const controller = new AbortController();
    abortRef.current = controller;
    setIsSequenceRunning(true);
    try {
      await executeSingleStage(stage, controller.signal);
      toast.success(`Completed Stage ${stage.index}`);
    } catch {
      // handled
    } finally {
      setIsSequenceRunning(false);
      setRunningStageId(null);
      abortRef.current = null;
    }
  };

  const handleStopSequence = () => {
    abortRef.current?.abort();
    setIsSequenceRunning(false);
    setRunningStageId(null);
    toast.info('Stopped growth sequence');
  };

  const handleLiveWeightGrowth = (op: 'net2wider' | 'net2deeper') => {
    if (!generatedTensors) {
      toast.error('Build an F32 browser seed model first (e.g. Micro Llama or Qwen2.5 Micro in F32) to execute live in-memory matrix growth.');
      return;
    }
    const f32Count = generatedTensors.filter((t) => t.dtype === 'F32').length;
    if (f32Count === 0) {
      toast.error('Switch Constraints -> Quantization to F32 and rebuild to execute exact Float32 Net2Wider/Net2Deeper weight surgery in-browser.');
      return;
    }
    const report = executeFunctionPreservingGrowth(generatedTensors, op, arch.seed ?? 42);
    setWeightGrowthReport(report);
    onReplaceTensors(
      report.grownTensors,
      `Executed live ${op}: ${formatParams(report.beforeParams)} → ${formatParams(report.afterParams)} params (max drift ${report.maxFunctionDrift.toExponential(1)})`
    );
    toast.success(`Live ${op} complete: ${formatParams(report.beforeParams)} → ${formatParams(report.afterParams)}`);
  };

  const downloadText = (filename: string, content: string, mime = 'text/plain') => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onLog(`Downloaded ${filename}`, 'success');
  };

  const handleDownloadJsonl = () => {
    if (samples.length === 0) {
      toast.error('Run at least one stage to generate distillation samples first.');
      return;
    }
    downloadText(`${arch.name}-distill-corpus.jsonl`, exportDistillationJsonl(samples), 'application/x-ndjson');
    toast.success(`Exported ${samples.length} samples to JSONL`);
  };

  const handleDownloadPythonPipeline = () => {
    const script = generateM5GrowthPythonScript(arch, serverConfig, stages);
    downloadText(`${arch.name}-m5-grow-pipeline.py`, script, 'text/x-python');
    toast.success('Exported Apple M5 Python growth & quantization pipeline');
  };

  const handleDownloadManifest = () => {
    const manifest = JSON.stringify(
      {
        target_architecture: arch,
        universal_inference_server: {
          provider: serverConfig.provider,
          base_url: serverConfig.baseUrl,
          teacher_model: serverConfig.teacherModel,
        },
        stages: stages.map((s) => ({
          stage: s.index,
          id: s.id,
          operation: s.operation,
          estimated_params: s.estimatedParams,
          active_params: s.activeParams,
          estimated_m5_bytes: s.estimatedM5SizeBytes,
          loss_formula: s.lossFormula,
          recommended_tokens_b: s.recommendedTokensB,
        })),
        collected_samples: samples.length,
      },
      null,
      2
    );
    downloadText(`${arch.name}-growth-manifest.json`, manifest, 'application/json');
    toast.success('Exported growth_manifest.json');
  };

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            M5 Frontier Presets & Teacher–Student Growth Studio
          </h1>
          <p className="text-xs text-muted-foreground mt-0.5">
            Connect any Universal Inference Server (MLX-LM, llama.cpp, Ollama, LM Studio, vLLM) to synthesize reasoning traces and progressively grow a 10–15 GB Apple M5 model past Qwen 2.5 toward Qwen 3.5+.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <Button variant="outline" size="sm" onClick={handleDownloadPythonPipeline} className="h-8 text-xs">
            <FileCode2 className="w-3.5 h-3.5 mr-1.5" />
            Export M5 Python Pipeline
          </Button>
          <Button variant="outline" size="sm" onClick={handleDownloadManifest} className="h-8 text-xs">
            <FileJson className="w-3.5 h-3.5 mr-1.5" />
            Manifest
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={handleDownloadJsonl}
            disabled={samples.length === 0}
            className="h-8 text-xs"
          >
            <Download className="w-3.5 h-3.5 mr-1.5" />
            JSONL ({samples.length})
          </Button>
        </div>
      </div>

      {/* Section 1: Apple Silicon M5 Frontier 10–15 GB Experimental Presets */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-muted-foreground">
            Apple Silicon M5 Experimental Presets (10–15 GB Target Footprint)
          </h2>
          <span className="text-xs text-muted-foreground">
            Low bar: Qwen 2.5 14B · High bar: Qwen 3.5 Hybrid MoE
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {m5Presets.map(([key, entry]) => {
            const pAudit = auditArchitecture(entry.config);
            const sizeGB = pAudit.estimatedFileBytes / (1024 * 1024 * 1024);
            const isSelected = arch.name === entry.config.name;
            return (
              <div
                key={key}
                className={`border rounded-lg p-4 flex flex-col justify-between gap-3 transition-colors ${
                  isSelected
                    ? 'border-primary bg-primary/5'
                    : 'border-border bg-card hover:bg-secondary/40'
                }`}
              >
                <div className="space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-foreground leading-snug">
                      {entry.label}
                    </span>
                    <span className="tabular-num text-xs font-semibold text-primary shrink-0">
                      {sizeGB.toFixed(1)} GB
                    </span>
                  </div>
                  <div className="text-[11px] text-muted-foreground flex flex-wrap items-center gap-1.5">
                    <span className="tabular-num">{formatParams(pAudit.paramCount)} total</span>
                    <span aria-hidden="true">·</span>
                    <span className="tabular-num text-foreground/85">
                      {formatParams(pAudit.activeParamCount)} active
                    </span>
                    {entry.m5Spec && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span
                          className={
                            entry.m5Spec.targetBar === 'Targets Qwen 3.5+'
                              ? 'text-emerald-400 font-medium'
                              : 'text-sky-400 font-medium'
                          }
                        >
                          {entry.m5Spec.targetBar}
                        </span>
                      </>
                    )}
                  </div>
                  {entry.m5Spec && (
                    <p className="text-[11px] text-muted-foreground leading-relaxed pt-1">
                      {entry.m5Spec.m5Advantage}
                    </p>
                  )}
                </div>

                <div className="flex items-center justify-between pt-2.5 border-t border-border/60 gap-2">
                  <span className="text-[10px] font-mono text-muted-foreground truncate">
                    {entry.config.exportConfig.quantization} · {pAudit.effectiveVirtualLayers}L
                    {entry.config.mtpHeads ? ` · ${entry.config.mtpHeads} MTP` : ''}
                  </span>
                  <Button
                    size="sm"
                    variant={isSelected ? 'default' : 'outline'}
                    className="h-7 text-xs shrink-0"
                    onClick={() => {
                      onApplyArchitecture(structuredClone(entry.config));
                      toast.success(`Loaded M5 preset: ${entry.label}`);
                    }}
                  >
                    {isSelected ? 'Active' : 'Select'}
                  </Button>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Section 2: Universal Inference Server Connector */}
      <div className="border border-border rounded-lg bg-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-foreground">
              Universal Inference Server (Teacher Endpoint)
            </h2>
            <p className="text-xs text-muted-foreground mt-0.5">
              Connects directly from your browser to local M5 servers or remote OpenAI-compatible clusters.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            {connState.status === 'connected' ? (
              <span className="text-emerald-400 flex items-center gap-1.5 font-medium">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Connected · {connState.models.length} model(s) · {connState.latencyMs}ms
              </span>
            ) : connState.status === 'error' ? (
              <span className="text-amber-400 flex items-center gap-1.5 font-medium">
                <AlertTriangle className="w-3.5 h-3.5" />
                Offline (Dry-Run Available)
              </span>
            ) : (
              <span className="text-muted-foreground">Not connected (Dry-Run mode ready)</span>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3">
          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Server Protocol</Label>
            <Select
              value={serverConfig.provider}
              onValueChange={(v) => handleProviderChange(v as ServerProviderType)}
            >
              <SelectTrigger className="h-9 text-xs bg-secondary border-border">
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="bg-popover border-border">
                {Object.values(SERVER_PROVIDER_PRESETS).map((p) => (
                  <SelectItem key={p.id} value={p.id} className="text-xs">
                    {p.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Base URL (/v1)</Label>
            <Input
              value={serverConfig.baseUrl}
              onChange={(e) => setServerConfig({ ...serverConfig, baseUrl: e.target.value })}
              placeholder="http://localhost:8080/v1"
              className="h-9 text-xs font-mono bg-secondary border-border"
            />
          </div>

          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Teacher Model ID</Label>
            {connState.models.length > 0 ? (
              <Select
                value={serverConfig.teacherModel}
                onValueChange={(v) => setServerConfig({ ...serverConfig, teacherModel: v })}
              >
                <SelectTrigger className="h-9 text-xs font-mono bg-secondary border-border">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-popover border-border">
                  {connState.models.map((m) => (
                    <SelectItem key={m} value={m} className="text-xs font-mono">
                      {m}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            ) : (
              <Input
                value={serverConfig.teacherModel}
                onChange={(e) => setServerConfig({ ...serverConfig, teacherModel: e.target.value })}
                placeholder="qwen3.5-72b / qwen2.5:32b"
                className="h-9 text-xs font-mono bg-secondary border-border"
              />
            )}
          </div>

          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Bearer Token (Optional)</Label>
            <div className="flex gap-2">
              <Input
                type="password"
                value={serverConfig.apiKey}
                onChange={(e) => setServerConfig({ ...serverConfig, apiKey: e.target.value })}
                placeholder="Session-only token"
                className="h-9 text-xs font-mono bg-secondary border-border"
              />
              <Button
                size="sm"
                onClick={handleTestConnection}
                disabled={connState.status === 'testing'}
                className="h-9 px-3 text-xs shrink-0"
              >
                {connState.status === 'testing' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <>
                    <Plug className="w-3.5 h-3.5 mr-1.5" />
                    Connect
                  </>
                )}
              </Button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-border/60 text-xs">
          <span className="font-mono text-[11px] text-muted-foreground">
            {SERVER_PROVIDER_PRESETS[serverConfig.provider].corsHint}
          </span>
          <label className="flex items-center gap-2 text-muted-foreground cursor-pointer">
            <Switch
              checked={serverConfig.requestLogprobs}
              onCheckedChange={(checked) =>
                setServerConfig({ ...serverConfig, requestLogprobs: checked })
              }
            />
            <span>Request Top-5 Logprobs for Soft-Target KL Distillation</span>
          </label>
        </div>

        {connState.error && (
          <div className="border border-amber-500/30 bg-amber-500/10 rounded-md px-3.5 py-2 text-xs text-amber-200">
            {connState.error}
          </div>
        )}
      </div>

      {/* Section 3: 6-Stage Teacher–Student Growing Sequence */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-5 py-4 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-foreground">
              6-Stage Teacher–Student Progressive Growth Sequence
            </h2>
            <p className="text-xs text-muted-foreground mt-0.5">
              Grows <span className="font-mono text-foreground">{arch.name}</span> from compact seed embryo → Net2Wider → Net2Deeper → MoE/MTP Upcycle → GRPO + M5 QAT.
            </p>
          </div>

          <div className="flex items-center gap-2">
            {isSequenceRunning ? (
              <Button variant="destructive" size="sm" onClick={handleStopSequence} className="h-8 text-xs">
                <Square className="w-3.5 h-3.5 mr-1.5" />
                Stop Sequence
              </Button>
            ) : (
              <Button size="sm" onClick={handleRunFullSequence} className="h-8 text-xs">
                <Play className="w-3.5 h-3.5 mr-1.5" />
                {connState.status === 'connected'
                  ? 'Execute Live Sequence'
                  : 'Execute Sequence (Dry-Run)'}
              </Button>
            )}
          </div>
        </div>

        {/* Optional Custom Domain Prompt Injection */}
        <div className="px-5 py-3 border-b border-border/70 bg-background/40 flex flex-wrap items-center gap-3">
          <Label className="text-xs text-muted-foreground whitespace-nowrap">
            Custom Distillation Prompt (Optional):
          </Label>
          <Input
            value={customPrompt}
            onChange={(e) => setCustomPrompt(e.target.value)}
            placeholder="Inject a domain-specific reasoning or coding prompt into Stage 2 teacher synthesis..."
            className="flex-1 min-w-[240px] h-8 text-xs bg-secondary border-border"
          />
        </div>

        <div className="divide-y divide-border/70">
          {stages.map((stage) => {
            const isRunning = runningStageId === stage.id;
            const isDone = Boolean(completedStages[stage.id]);
            return (
              <div
                key={stage.id}
                className={`p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4 transition-colors ${
                  isRunning ? 'bg-primary/10' : 'hover:bg-secondary/20'
                }`}
              >
                <div className="space-y-1 flex-1 min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-foreground">{stage.title}</span>
                    {isDone && (
                      <span className="text-[11px] text-emerald-400 flex items-center gap-1">
                        <CheckCircle2 className="w-3 h-3" />
                        Done
                      </span>
                    )}
                    {isRunning && (
                      <span className="text-[11px] text-primary flex items-center gap-1">
                        <Loader2 className="w-3 h-3 animate-spin" />
                        Synthesizing...
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-muted-foreground leading-relaxed">{stage.objective}</p>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted-foreground pt-0.5">
                    <span className="tabular-num text-foreground/85">
                      {formatParams(stage.estimatedParams)} params ({formatParams(stage.activeParams)} active)
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="tabular-num">
                      d={stage.targetArch.hiddenSize}, {stage.targetArch.numLayers}L
                    </span>
                    <span aria-hidden="true">·</span>
                    <span className="tabular-num">Est: {formatBytes(stage.estimatedM5SizeBytes)}</span>
                    <span aria-hidden="true">·</span>
                    <span className="tabular-num">{stage.recommendedTokensB}B tokens</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono text-primary/90">{stage.lossFormula}</span>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      onApplyArchitecture(structuredClone(stage.targetArch));
                      toast.info(`Loaded Stage ${stage.index} architecture into workbench`);
                    }}
                    className="h-7 text-xs whitespace-nowrap"
                  >
                    Load Stage Arch
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={isSequenceRunning}
                    onClick={() => handleRunSingleStage(stage)}
                    className="h-7 text-xs whitespace-nowrap"
                  >
                    <Play className="w-3 h-3 mr-1" />
                    Run
                  </Button>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Section 4: Live In-Browser Weight Surgery (Net2Wider / Net2Deeper on built F32 Seed) */}
      <div className="border border-border rounded-lg bg-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-foreground">
              Live In-Browser Function-Preserving Weight Surgery
            </h2>
            <p className="text-xs text-muted-foreground mt-0.5">
              Execute real mathematical Net2Wider (HyperCloning) or Net2Deeper (zero-residual insertion) directly on forged F32 student tensors right inside the browser.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => handleLiveWeightGrowth('net2wider')}
              className="h-8 text-xs"
            >
              <Cpu className="w-3.5 h-3.5 mr-1.5" />
              Run Net2Wider (2×)
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => handleLiveWeightGrowth('net2deeper')}
              className="h-8 text-xs"
            >
              <Layers className="w-3.5 h-3.5 mr-1.5" />
              Run Net2Deeper (+1L)
            </Button>
          </div>
        </div>

        {weightGrowthReport && (
          <div className="border border-emerald-500/30 bg-emerald-500/5 rounded-md px-4 py-2.5 text-xs flex flex-wrap items-center gap-3 text-emerald-300">
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span className="font-mono uppercase">{weightGrowthReport.operation}</span>
            <span className="tabular-num">
              {formatParams(weightGrowthReport.beforeParams)}{' '}
              <ArrowRight className="w-3 h-3 inline mx-1" />{' '}
              {formatParams(weightGrowthReport.afterParams)} params
            </span>
            <span aria-hidden="true">·</span>
            <span className="tabular-num">
              {weightGrowthReport.beforeTensors} → {weightGrowthReport.afterTensors} tensors
            </span>
            <span aria-hidden="true">·</span>
            <span className="tabular-num">
              Max function drift: {weightGrowthReport.maxFunctionDrift.toExponential(1)}
            </span>
          </div>
        )}
      </div>

      {/* Section 4b: 32 GB Apple M5 Local MLX Execution Playbook (Metal 4 TensorOps, macOS 26.2+) */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-5 py-4 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-foreground flex items-center gap-2">
              <Terminal className="w-4 h-4 text-primary" />
              32 GB Apple M5 Local MLX Execution Playbook (macOS 26.2+ Metal 4 TensorOps)
            </h2>
            <p className="text-xs text-muted-foreground mt-0.5">
              Trains on M5 GPU Neural Accelerators via native MLX (<span className="font-mono">mlx_lm.lora</span> / <span className="font-mono">mlx-tune</span>) with mandatory <span className="font-mono">--grad-checkpoint</span> and <span className="font-mono">--mask-prompt</span>.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={handleCopyPlaybook} className="h-8 text-xs">
              {copiedPlaybook ? <Check className="w-3.5 h-3.5 mr-1.5" /> : <Copy className="w-3.5 h-3.5 mr-1.5" />}
              {copiedPlaybook ? 'Copied' : 'Copy Commands'}
            </Button>
            <Button variant="outline" size="sm" onClick={handleDownloadMlxTune} className="h-8 text-xs">
              <FileCode2 className="w-3.5 h-3.5 mr-1.5" />
              Export mlx-tune (Unsloth-Portable)
            </Button>
          </div>
        </div>

        <div className="p-5 space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div className="space-y-1">
              <Label className="text-[11px] text-muted-foreground">Adapter Type</Label>
              <Select
                value={mlxFineTuneType}
                onValueChange={(v) => setMlxFineTuneType(v as 'lora' | 'dora')}
              >
                <SelectTrigger className="h-8 text-xs bg-secondary border-border">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-popover border-border">
                  <SelectItem value="dora" className="text-xs">DoRA (Best Quality)</SelectItem>
                  <SelectItem value="lora" className="text-xs">LoRA (Standard)</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1">
              <Label className="text-[11px] text-muted-foreground">Base Precision</Label>
              <Select
                value={String(mlxQuantBits)}
                onValueChange={(v) => setMlxQuantBits(Number(v) as 4 | 8 | 16)}
              >
                <SelectTrigger className="h-8 text-xs bg-secondary border-border">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-popover border-border">
                  <SelectItem value="4" className="text-xs">4-bit QLoRA (group=64)</SelectItem>
                  <SelectItem value="8" className="text-xs">8-bit QLoRA</SelectItem>
                  <SelectItem value="16" className="text-xs">BF16 LoRA (≤7B)</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1">
              <Label className="text-[11px] text-muted-foreground">Adapted Layers</Label>
              <Select
                value={String(mlxNumLayers)}
                onValueChange={(v) => setMlxNumLayers(Number(v))}
              >
                <SelectTrigger className="h-8 text-xs font-mono bg-secondary border-border">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-popover border-border">
                  <SelectItem value="4" className="text-xs font-mono">4 layers (Low RAM)</SelectItem>
                  <SelectItem value="8" className="text-xs font-mono">8 layers (Safe)</SelectItem>
                  <SelectItem value="16" className="text-xs font-mono">16 layers (Default)</SelectItem>
                  <SelectItem value={String(arch.numLayers)} className="text-xs font-mono">
                    All {arch.numLayers} layers
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1">
              <Label className="text-[11px] text-muted-foreground">Max Seq Len</Label>
              <Select
                value={String(mlxSeqLen)}
                onValueChange={(v) => setMlxSeqLen(Number(v))}
              >
                <SelectTrigger className="h-8 text-xs font-mono bg-secondary border-border">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-popover border-border">
                  <SelectItem value="2048" className="text-xs font-mono">2,048 tokens</SelectItem>
                  <SelectItem value="4096" className="text-xs font-mono">4,096 tokens</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1">
              <Label className="text-[11px] text-muted-foreground">Chassis Thermal</Label>
              <Select
                value={mlxChassis}
                onValueChange={(v) => setMlxChassis(v as 'mbp-pro' | 'mba-air')}
              >
                <SelectTrigger className="h-8 text-xs bg-secondary border-border">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="bg-popover border-border">
                  <SelectItem value="mbp-pro" className="text-xs">M5 MacBook Pro (Fan)</SelectItem>
                  <SelectItem value="mba-air" className="text-xs">M5 MacBook Air (Fanless)</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="text-muted-foreground">
              Modeled 32 GB M5 Peak (with <span className="font-mono">--grad-checkpoint</span>):{' '}
              <strong
                className={`tabular-num ${
                  mlxMemoryEst.fit32GB === 'fits-default'
                    ? 'text-emerald-400'
                    : mlxMemoryEst.fit32GB === 'needs-sysctl'
                      ? 'text-amber-400'
                      : 'text-red-400'
                }`}
              >
                {mlxMemoryEst.totalPeakGB.toFixed(2)} GB
              </strong>{' '}
              — {mlxMemoryEst.verdictText}
            </span>
          </div>

          <pre className="bg-background/80 border border-border rounded-md p-4 text-[11px] font-mono text-foreground/90 overflow-x-auto leading-relaxed max-h-72 overflow-y-auto custom-scrollbar">
            {mlxPlaybookText}
          </pre>
        </div>
      </div>

      {/* Section 5: Harvested Teacher Distillation Corpus */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
          <span className="text-xs font-semibold text-foreground">
            Harvested Distillation Corpus ({samples.length} traces)
          </span>
          {samples.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setSamples([])}
              className="h-7 text-xs text-muted-foreground hover:text-red-400"
            >
              <Trash2 className="w-3.5 h-3.5 mr-1" />
              Clear
            </Button>
          )}
        </div>

        {samples.length === 0 ? (
          <div className="p-8 text-center text-xs text-muted-foreground">
            No distillation trajectories captured yet. Connect a Universal Inference Server (or run Dry-Run) and execute any growth stage above.
          </div>
        ) : (
          <div className="divide-y divide-border/60 max-h-96 overflow-y-auto custom-scrollbar">
            {samples.map((s) => (
              <div key={s.id} className="p-4 space-y-2 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="font-medium text-foreground">
                    {s.domain}{' '}
                    <span className="text-muted-foreground font-normal">
                      · {s.teacherModel} · {s.source === 'live-server' ? 'Live Server' : 'Dry-Run'}
                    </span>
                  </div>
                  <span className="tabular-num text-[11px] text-muted-foreground">
                    {s.tokensGenerated} tok · {s.latencyMs}ms
                    {s.topLogprobsCaptured ? ' · Logprobs OK' : ''}
                  </span>
                </div>
                <div className="text-muted-foreground">
                  <span className="font-medium text-foreground/80">Prompt:</span> {s.prompt}
                </div>
                {s.reasoningTrace && (
                  <pre className="bg-secondary/60 border border-border rounded-sm p-2.5 text-[11px] font-mono text-muted-foreground whitespace-pre-wrap max-h-28 overflow-y-auto">
                    {s.reasoningTrace}
                  </pre>
                )}
                <div className="bg-background/60 border border-border rounded-sm p-2.5 text-foreground/90 whitespace-pre-wrap max-h-36 overflow-y-auto leading-relaxed">
                  {s.teacherResponse}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
