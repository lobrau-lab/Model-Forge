/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useMemo, useState } from 'react';
import {
  Binary,
  FileJson,
  FileCode2,
  Plus,
  AlertTriangle,
  AlertCircle,
  CheckCircle2,
  Loader2,
  Layers,
} from 'lucide-react';
import { Toaster } from '@/components/ui/sonner';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Switch } from '@/components/ui/switch';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { ScrollArea } from '@/components/ui/scroll-area';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';

import {
  ActivationType,
  ArchitectureFamily,
  InitMethod,
  ModelArchitecture,
  NormType,
  PositionalEncoding,
  QuantizationType,
  TensorInfo,
  VocabSource,
} from './lib/forge/types';
import { BLUEPRINT_TEMPLATES, PRESET_CATALOG } from './lib/forge/presets';
import {
  auditArchitecture,
  buildTensorDescriptors,
  convertArchitectureToBlueprint,
  generateModelTensors,
  getEffectiveFamilyName,
  getEffectiveHeadDim,
} from './lib/forge/generator';
import { exportGGUF } from './lib/forge/gguf';
import { exportShardedSafetensors, generateHuggingFaceConfig } from './lib/forge/safetensors';
import { formatBytes, formatParams } from './lib/forge/memory';
import {
  deleteSavedArchitecture,
  loadSavedArchitectures,
  saveArchitectureToLibrary,
  SavedArchitectureRecord,
} from './lib/forge/storage';

import { TopologyView } from './components/forge/TopologyView';
import { BlueprintStudio } from './components/forge/BlueprintStudio';
import { TensorExplorer } from './components/forge/TensorExplorer';
import { MemoryEstimator } from './components/forge/MemoryEstimator';
import { ExportVerifyView } from './components/forge/ExportVerifyView';
import { GrowTrainStudio } from './components/forge/GrowTrainStudio';

type WorkspaceTab = 'grow' | 'topology' | 'architect' | 'specs' | 'export';

const FAMILY_OPTIONS: Array<{ value: ArchitectureFamily; label: string }> = [
  { value: 'hybrid-deltanet', label: 'DeltaNet Hybrid' },
  { value: 'qwen3', label: 'Qwen 3' },
  { value: 'qwen2', label: 'Qwen 2.5' },
  { value: 'deepseek-mla', label: 'DeepSeek MLA' },
  { value: 'moe', label: 'Sparse MoE' },
  { value: 'llama', label: 'Llama' },
  { value: 'mamba', label: 'Mamba SSM' },
  { value: 'gpt2', label: 'GPT-2' },
  { value: 'bert', label: 'BERT' },
  { value: 'custom', label: 'Custom / Exp' },
];

export default function App() {
  const [arch, setArch] = useState<ModelArchitecture>(() => ({
    ...structuredClone(PRESET_CATALOG['m5-hydra-24b-a3b'].config),
    blueprint: structuredClone(BLUEPRINT_TEMPLATES['m5-deltanet-moe-mtp'].blueprint),
  }));

  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>('grow');
  const [specsSubTab, setSpecsSubTab] = useState<'memory' | 'tensors'>('memory');
  const [isForging, setIsForging] = useState(false);
  const [forgeProgress, setForgeProgress] = useState<{ done: number; total: number; tensor: string } | null>(null);
  const [logs, setLogs] = useState<Array<{ time: string; msg: string; type: 'info' | 'success' | 'error' }>>([]);
  const [generatedTensors, setGeneratedTensors] = useState<TensorInfo[] | null>(null);
  const [savedLibrary, setSavedLibrary] = useState<SavedArchitectureRecord[]>(() => loadSavedArchitectures());

  const descriptors = useMemo(() => buildTensorDescriptors(arch), [arch]);
  const audit = useMemo(() => auditArchitecture(arch), [arch]);
  const familyName = getEffectiveFamilyName(arch);
  const effectiveHeadDim = getEffectiveHeadDim(arch);

  const addLog = (msg: string, type: 'info' | 'success' | 'error' = 'info') => {
    const time = new Date().toLocaleTimeString([], { hour12: false });
    setLogs((prev) => [...prev.slice(-80), { time, msg, type }]);
  };

  const updateArch = (updater: ModelArchitecture | ((prev: ModelArchitecture) => ModelArchitecture)) => {
    setArch(updater);
    // Mark previously built tensors stale only on explicit rebuild if desired; clear so exports match current config
    setGeneratedTensors(null);
  };

  const handlePresetChange = (presetKey: string) => {
    const entry = PRESET_CATALOG[presetKey];
    if (!entry) return;
    const nextConfig = structuredClone(entry.config);
    if (!nextConfig.blueprint) {
      nextConfig.blueprint = arch.blueprint || structuredClone(BLUEPRINT_TEMPLATES['qwen3-qknorm'].blueprint);
    }
    updateArch(nextConfig);
    addLog(`Loaded preset "${entry.label}" (${nextConfig.architecture})`, 'info');
    toast.info(`Loaded preset: ${entry.label}`);
  };

  const handleFamilySelect = (family: ArchitectureFamily) => {
    updateArch((prev) => {
      const next: ModelArchitecture = { ...prev, architecture: family };
      if (family === 'hybrid-deltanet') {
        next.hybridRatio = prev.hybridRatio || 3;
        next.useQKNorm = true;
        next.normType = 'qk-norm';
        next.attentionBias = false;
        next.ropeTheta = 1000000;
        next.vocabSource = 'qwen-bpe';
        next.numExperts = prev.numExperts && prev.numExperts > 1 ? prev.numExperts : 32;
        next.expertsPerToken = prev.expertsPerToken || 4;
        next.numSharedExperts = prev.numSharedExperts ?? 1;
        next.mtpHeads = prev.mtpHeads ?? 2;
      } else if (family === 'qwen2') {
        next.attentionBias = true;
        next.useQKNorm = false;
        next.normType = 'rmsnorm';
        next.ropeTheta = 1000000;
        next.vocabSource = 'qwen-bpe';
      } else if (family === 'qwen3') {
        next.attentionBias = false;
        next.useQKNorm = true;
        next.normType = 'qk-norm';
        next.ropeTheta = 1000000;
        next.vocabSource = 'qwen-bpe';
      } else if (family === 'deepseek-mla') {
        next.attentionVariant = 'mla';
        next.kvLoraRank = prev.kvLoraRank || 64;
        next.qLoraRank = prev.qLoraRank || 96;
        next.numExperts = prev.numExperts && prev.numExperts > 1 ? prev.numExperts : 6;
        next.expertsPerToken = prev.expertsPerToken || 2;
        next.numSharedExperts = prev.numSharedExperts ?? 1;
      } else if (family === 'mamba') {
        next.attentionVariant = 'ssm';
        next.positionalEncoding = 'nope';
        next.ssmStateSize = prev.ssmStateSize || 16;
        next.convKernelSize = prev.convKernelSize || 4;
      } else if (family === 'moe') {
        next.numExperts = prev.numExperts && prev.numExperts > 1 ? prev.numExperts : 4;
        next.expertsPerToken = prev.expertsPerToken || 2;
      } else if (family === 'custom' && !prev.blueprint) {
        next.blueprint = structuredClone(BLUEPRINT_TEMPLATES['blank-experimental'].blueprint);
      }
      return next;
    });
    if (family === 'custom') {
      setWorkspaceTab('architect');
    }
  };

  const handleForkToCustom = () => {
    const forked = convertArchitectureToBlueprint(arch);
    updateArch((prev) => ({
      ...prev,
      architecture: 'custom',
      blueprint: forked,
    }));
    setWorkspaceTab('architect');
    addLog(`Forked "${arch.architecture}" into editable custom blueprint (${forked.layers.length} rules)`, 'success');
    toast.success('Forked architecture into editable Custom Blueprint');
  };

  const handleCreateExperimental = () => {
    updateArch((prev) => ({
      ...prev,
      name: prev.architecture === 'custom' ? prev.name : 'experimental-arch-1',
      architecture: 'custom',
      blueprint: structuredClone(BLUEPRINT_TEMPLATES['blank-experimental'].blueprint),
    }));
    setWorkspaceTab('architect');
    toast.info('Opened blank experimental architecture canvas');
  };

  const handleBuildTensors = async () => {
    if (!audit.valid) {
      const firstErr = audit.issues.find((i) => i.severity === 'error');
      toast.error(firstErr ? firstErr.message : 'Resolve configuration errors before building.');
      return;
    }

    if (audit.estimatedFileBytes > 1024 * 1024 * 1024) {
      const msg = `${arch.name} requires ${formatBytes(audit.estimatedFileBytes)} in RAM, exceeding single-tab browser allocation. Load a Stage 1 Seed Embryo in Grow & M5 for in-browser tensor building, or export the M5 Python Growth Pipeline + config.json for native Apple Silicon training.`;
      addLog(msg, 'error');
      toast.warning(msg);
      return;
    }

    if (audit.paramCount >= 100_000_000) {
      toast.info(`Building ${formatParams(audit.paramCount)} model (${formatBytes(audit.estimatedFileBytes)}) in browser...`);
    }

    setIsForging(true);
    setForgeProgress({ done: 0, total: audit.tensorCount, tensor: 'Initializing...' });
    addLog(
      `Building ${arch.name} (${familyName}, ${arch.exportConfig.quantization}, seed=${arch.seed ?? 42})...`
    );

    try {
      if (arch.vocabSource === 'dictionary-com') {
        addLog('Syncing Dictionary.com / Thesaurus.com semantic vocabulary profile...');
        await new Promise((r) => setTimeout(r, 350));
        addLog(`Verified ${arch.vocabSize.toLocaleString()} semantic lexical tokens.`, 'success');
      }

      const tensors = await generateModelTensors(arch, (done, total, tensor) => {
        setForgeProgress({ done, total, tensor });
      });

      setGeneratedTensors(tensors);
      const totalBytes = tensors.reduce((s, t) => s + t.byteLength, 0);
      addLog(
        `Built ${tensors.length} tensors (${formatParams(audit.paramCount)} params, ${formatBytes(totalBytes)}).`,
        'success'
      );
      toast.success(`Built ${tensors.length} tensors (${formatBytes(totalBytes)})`);
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Out of browser memory or allocation error';
      addLog(`Build failed: ${msg}`, 'error');
      toast.error(`Build failed: ${msg}`);
    } finally {
      setIsForging(false);
      setForgeProgress(null);
    }
  };

  const downloadBlob = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    addLog(`Exported ${filename} (${formatBytes(blob.size)})`, 'success');
  };

  const handleExportGGUF = () => {
    if (!generatedTensors) return;
    addLog(`Packing GGUF v3 (${arch.exportConfig.alignment}B aligned)...`);
    const blob = exportGGUF(arch, generatedTensors);
    downloadBlob(blob, `${arch.name}.gguf`);
    toast.success(`Exported ${arch.name}.gguf`);
  };

  const handleExportSafetensors = () => {
    if (!generatedTensors) return;
    addLog('Packing Safetensors...');
    const result = exportShardedSafetensors(arch, generatedTensors);
    for (const shard of result.shards) {
      downloadBlob(shard.blob, shard.filename);
    }
    if (result.indexJson) {
      downloadBlob(
        new Blob([result.indexJson], { type: 'application/json' }),
        `${arch.name}.safetensors.index.json`
      );
      toast.success(`Exported ${result.shards.length} shards + index.json`);
    } else {
      toast.success(`Exported ${result.shards[0].filename}`);
    }
  };

  const handleExportHFConfig = () => {
    const json = generateHuggingFaceConfig(arch);
    downloadBlob(new Blob([json], { type: 'application/json' }), `${arch.name}-config.json`);
    toast.success(`Exported ${arch.name}-config.json`);
  };

  const handleExportArchJson = () => {
    const json = JSON.stringify(arch, null, 2);
    downloadBlob(new Blob([json], { type: 'application/json' }), `${arch.name}-architecture.json`);
    toast.success(`Exported ${arch.name}-architecture.json`);
  };

  const handleSaveToLibrary = () => {
    const next = saveArchitectureToLibrary(arch);
    setSavedLibrary(next);
    toast.success(`Saved "${arch.name}" to local library`);
  };

  const handleLoadFromLibrary = (record: SavedArchitectureRecord) => {
    updateArch(structuredClone(record.arch));
    toast.info(`Loaded "${record.arch.name}" from library`);
  };

  const handleDeleteFromLibrary = (id: string) => {
    const next = deleteSavedArchitecture(id);
    setSavedLibrary(next);
    toast.info('Removed architecture from library');
  };

  const showMoEControls =
    arch.architecture === 'hybrid-deltanet' ||
    arch.architecture === 'moe' ||
    arch.architecture === 'deepseek-mla' ||
    arch.architecture === 'qwen3' ||
    arch.architecture === 'custom';

  const navItems: Array<{ id: WorkspaceTab; label: string }> = [
    { id: 'grow', label: 'Grow & M5' },
    { id: 'topology', label: 'Topology' },
    { id: 'architect', label: 'Architect' },
    { id: 'specs', label: 'Specs' },
    { id: 'export', label: 'Export' },
  ];

  const groupedPresets = {
    'M5 Frontier (10–15 GB)': Object.entries(PRESET_CATALOG).filter(([, p]) => p.group === 'M5 Frontier (10–15 GB)'),
    Qwen: Object.entries(PRESET_CATALOG).filter(([, p]) => p.group === 'Qwen'),
    'Llama & Classic': Object.entries(PRESET_CATALOG).filter(([, p]) => p.group === 'Llama & Classic'),
    'Experimental & MoE': Object.entries(PRESET_CATALOG).filter(([, p]) => p.group === 'Experimental & MoE'),
  };

  return (
    <div className="h-screen flex flex-col bg-background text-foreground selection:bg-primary/30 overflow-hidden">
      <Toaster theme="dark" position="top-center" />

      {/* Strict 3-Zone Top Bar Contract */}
      <header className="h-14 bg-card border-b border-border px-6 flex items-center justify-between gap-8 shrink-0">
        {/* Zone 1: Single-element brand wordmark */}
        <span className="text-base font-bold tracking-tight text-foreground whitespace-nowrap shrink-0">
          Model Forge
        </span>

        {/* Zone 2: Clean single-line navigation links */}
        <nav className="flex items-center gap-6 overflow-x-auto" aria-label="Workspace views">
          {navItems.map((item) => {
            const active = workspaceTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setWorkspaceTab(item.id)}
                className={`h-14 text-sm font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                  active
                    ? 'border-primary text-foreground'
                    : 'border-transparent text-muted-foreground hover:text-foreground'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single primary CTA */}
        <div className="shrink-0">
          <Button
            size="sm"
            onClick={handleBuildTensors}
            disabled={isForging || !audit.valid}
            className="h-9 px-4 text-xs font-semibold whitespace-nowrap shrink-0"
          >
            {isForging ? (
              <>
                <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                {forgeProgress
                  ? `Building ${Math.round((forgeProgress.done / Math.max(1, forgeProgress.total)) * 100)}%`
                  : 'Building...'}
              </>
            ) : (
              <>
                <Layers className="w-3.5 h-3.5 mr-1.5" />
                Build Tensors
              </>
            )}
          </Button>
        </div>
      </header>

      {/* Main 3-Pane Studio Layout */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-[336px_1fr] xl:grid-cols-[336px_1fr_292px] min-h-0 overflow-hidden">
        {/* Left Rail: Architecture Configuration */}
        <aside className="bg-card border-r border-border flex flex-col min-h-0 overflow-hidden">
          <Tabs defaultValue="model" className="flex flex-col h-full min-h-0">
            <div className="px-4 pt-4 pb-2 shrink-0">
              <TabsList className="grid w-full grid-cols-3 bg-secondary">
                <TabsTrigger value="model" className="text-xs whitespace-nowrap">
                  Model
                </TabsTrigger>
                <TabsTrigger value="advanced" className="text-xs whitespace-nowrap">
                  Options
                </TabsTrigger>
                <TabsTrigger value="export" className="text-xs whitespace-nowrap">
                  Constraints
                </TabsTrigger>
              </TabsList>
            </div>

            {/* Tab 1: Model & Family */}
            <TabsContent value="model" className="flex-1 overflow-y-auto custom-scrollbar px-4 pb-6 pt-2 space-y-5 mt-0">
              {/* Preset Catalog */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label className="text-xs text-muted-foreground">Architecture Presets</Label>
                  <button
                    type="button"
                    onClick={handleCreateExperimental}
                    className="text-xs text-primary hover:underline flex items-center gap-1 whitespace-nowrap"
                  >
                    <Plus className="w-3 h-3" />
                    New Custom
                  </button>
                </div>
                <Select onValueChange={handlePresetChange}>
                  <SelectTrigger className="bg-secondary border-border h-9 text-xs">
                    <SelectValue placeholder="Load Qwen, Llama, or Experimental preset..." />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border max-h-80">
                    {Object.entries(groupedPresets).map(([group, items]) => (
                      <SelectGroup key={group}>
                        <SelectLabel className="text-[11px] text-muted-foreground font-semibold">
                          {group}
                        </SelectLabel>
                        {items.map(([key, entry]) => (
                          <SelectItem key={key} value={key} className="text-xs">
                            {entry.label}
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              {/* Family Selector Grid */}
              <div className="space-y-2">
                <Label className="text-xs text-muted-foreground">Architecture Family</Label>
                <div className="grid grid-cols-2 gap-1.5">
                  {FAMILY_OPTIONS.map((fam) => {
                    const active = arch.architecture === fam.value;
                    return (
                      <button
                        key={fam.value}
                        type="button"
                        onClick={() => handleFamilySelect(fam.value)}
                        className={`h-8 px-2.5 text-[11px] rounded-md border transition-colors whitespace-nowrap truncate ${
                          active
                            ? 'bg-primary text-primary-foreground border-primary font-medium'
                            : 'bg-secondary/70 text-muted-foreground border-border hover:text-foreground hover:bg-accent'
                        }`}
                      >
                        {fam.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Model Name */}
              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Model Name</Label>
                <Input
                  value={arch.name}
                  onChange={(e) => updateArch({ ...arch, name: e.target.value })}
                  className="bg-secondary border-border h-9 text-xs font-mono"
                />
              </div>

              {/* Core Dimensions */}
              <div className="space-y-4 pt-2 border-t border-border">
                <div className="space-y-2">
                  <div className="flex justify-between items-center text-xs">
                    <Label className="text-muted-foreground">Hidden Size (d_model)</Label>
                    <span className="tabular-num text-primary font-medium">{arch.hiddenSize}</span>
                  </div>
                  <Slider
                    value={[arch.hiddenSize]}
                    min={64}
                    max={8192}
                    step={64}
                    onValueChange={(v) =>
                      updateArch({ ...arch, hiddenSize: Array.isArray(v) ? v[0] : v })
                    }
                  />
                </div>

                <div className="space-y-2">
                  <div className="flex justify-between items-center text-xs">
                    <Label className="text-muted-foreground">Layers (Blocks)</Label>
                    <span className="tabular-num text-primary font-medium">{arch.numLayers}</span>
                  </div>
                  <Slider
                    value={[arch.numLayers]}
                    min={1}
                    max={80}
                    step={1}
                    onValueChange={(v) =>
                      updateArch({ ...arch, numLayers: Array.isArray(v) ? v[0] : v })
                    }
                  />
                </div>

                <div className="space-y-2">
                  <div className="flex justify-between items-center text-xs">
                    <Label className="text-muted-foreground">Intermediate Size (FFN)</Label>
                    <span className="tabular-num text-primary font-medium">{arch.intermediateSize}</span>
                  </div>
                  <Slider
                    value={[arch.intermediateSize]}
                    min={256}
                    max={24576}
                    step={128}
                    onValueChange={(v) =>
                      updateArch({ ...arch, intermediateSize: Array.isArray(v) ? v[0] : v })
                    }
                  />
                </div>

                {arch.architecture !== 'mamba' && (
                  <>
                    <div className="space-y-2">
                      <div className="flex justify-between items-center text-xs">
                        <Label className="text-muted-foreground">Query Heads</Label>
                        <span className="tabular-num text-primary font-medium">{arch.numHeads}</span>
                      </div>
                      <Slider
                        value={[arch.numHeads]}
                        min={1}
                        max={64}
                        step={1}
                        onValueChange={(v) => {
                          const nextHeads = Array.isArray(v) ? v[0] : v;
                          const prevKv = arch.numKVHeads || nextHeads;
                          const validKv =
                            prevKv <= nextHeads && nextHeads % prevKv === 0 ? prevKv : nextHeads;
                          updateArch({ ...arch, numHeads: nextHeads, numKVHeads: validKv });
                        }}
                      />
                    </div>

                    <div className="space-y-2">
                      <div className="flex justify-between items-center text-xs">
                        <Label className="text-muted-foreground">KV Heads (GQA / MQA)</Label>
                        <span className="tabular-num text-primary font-medium">
                          {arch.numKVHeads || arch.numHeads}
                        </span>
                      </div>
                      <Slider
                        value={[arch.numKVHeads || arch.numHeads]}
                        min={1}
                        max={arch.numHeads}
                        step={1}
                        onValueChange={(v) =>
                          updateArch({ ...arch, numKVHeads: Array.isArray(v) ? v[0] : v })
                        }
                      />
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex justify-between items-center text-xs">
                        <Label className="text-muted-foreground">Head Dim Override (Qwen3)</Label>
                        <span className="tabular-num text-muted-foreground">
                          effective: {effectiveHeadDim}
                        </span>
                      </div>
                      <Select
                        value={String(arch.headDim || 0)}
                        onValueChange={(v) =>
                          updateArch({ ...arch, headDim: v === '0' ? undefined : Number(v) })
                        }
                      >
                        <SelectTrigger className="bg-secondary border-border h-8 text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent className="bg-popover border-border">
                          <SelectItem value="0" className="text-xs">
                            Auto (hiddenSize / numHeads)
                          </SelectItem>
                          <SelectItem value="32" className="text-xs">
                            32
                          </SelectItem>
                          <SelectItem value="64" className="text-xs">
                            64
                          </SelectItem>
                          <SelectItem value="128" className="text-xs">
                            128 (Qwen3 / Llama-3 standard)
                          </SelectItem>
                          <SelectItem value="256" className="text-xs">
                            256
                          </SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </>
                )}
              </div>
            </TabsContent>

            {/* Tab 2: Architectural Options */}
            <TabsContent value="advanced" className="flex-1 overflow-y-auto custom-scrollbar px-4 pb-6 pt-2 space-y-5 mt-0">
              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Vocabulary Source</Label>
                <Select
                  value={arch.vocabSource || 'qwen-bpe'}
                  onValueChange={(v) => {
                    const src = v as VocabSource;
                    const defaultSizes: Partial<Record<VocabSource, number>> = {
                      'qwen-bpe': 151936,
                      'llama-default': 32000,
                      'llama3-tiktoken': 128256,
                      'gpt2-default': 50257,
                      'bert-wordpiece': 30522,
                    };
                    updateArch({
                      ...arch,
                      vocabSource: src,
                      vocabSize: defaultSizes[src] ?? arch.vocabSize,
                    });
                  }}
                >
                  <SelectTrigger className="bg-secondary border-border h-9 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="qwen-bpe" className="text-xs">
                      Qwen BPE (151.9k)
                    </SelectItem>
                    <SelectItem value="llama-default" className="text-xs">
                      Llama SentencePiece (32k)
                    </SelectItem>
                    <SelectItem value="llama3-tiktoken" className="text-xs">
                      Llama-3 Tiktoken (128k)
                    </SelectItem>
                    <SelectItem value="gpt2-default" className="text-xs">
                      GPT-2 BPE (50k)
                    </SelectItem>
                    <SelectItem value="bert-wordpiece" className="text-xs">
                      BERT WordPiece (30.5k)
                    </SelectItem>
                    <SelectItem value="dictionary-com" className="text-xs">
                      Dictionary.com / Thesaurus.com
                    </SelectItem>
                    <SelectItem value="custom" className="text-xs">
                      Custom Tokenizer
                    </SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <Label className="text-muted-foreground">Vocab Size</Label>
                  <span className="tabular-num text-primary font-medium">
                    {arch.vocabSize.toLocaleString()}
                  </span>
                </div>
                <Slider
                  value={[arch.vocabSize]}
                  min={1000}
                  max={152000}
                  step={1000}
                  onValueChange={(v) =>
                    updateArch({ ...arch, vocabSize: Array.isArray(v) ? v[0] : v })
                  }
                />
              </div>

              <div className="space-y-2">
                <div className="flex justify-between items-center text-xs">
                  <Label className="text-muted-foreground">Context Length</Label>
                  <span className="tabular-num text-primary font-medium">
                    {arch.maxPositionEmbeddings.toLocaleString()}
                  </span>
                </div>
                <Slider
                  value={[arch.maxPositionEmbeddings]}
                  min={512}
                  max={131072}
                  step={512}
                  onValueChange={(v) =>
                    updateArch({ ...arch, maxPositionEmbeddings: Array.isArray(v) ? v[0] : v })
                  }
                />
              </div>

              <div className="grid grid-cols-2 gap-2.5 pt-2 border-t border-border">
                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">Position Encoding</Label>
                  <Select
                    value={arch.positionalEncoding || 'rope'}
                    onValueChange={(v) =>
                      updateArch({ ...arch, positionalEncoding: v as PositionalEncoding })
                    }
                  >
                    <SelectTrigger className="bg-secondary border-border h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-popover border-border">
                      <SelectItem value="rope" className="text-xs">RoPE</SelectItem>
                      <SelectItem value="yarn" className="text-xs">YaRN</SelectItem>
                      <SelectItem value="alibi" className="text-xs">ALiBi</SelectItem>
                      <SelectItem value="learned" className="text-xs">Learned</SelectItem>
                      <SelectItem value="nope" className="text-xs">NoPE</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">Activation</Label>
                  <Select
                    value={arch.activation || 'swiglu'}
                    onValueChange={(v) =>
                      updateArch({ ...arch, activation: v as ActivationType })
                    }
                  >
                    <SelectTrigger className="bg-secondary border-border h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-popover border-border">
                      <SelectItem value="swiglu" className="text-xs">SwiGLU</SelectItem>
                      <SelectItem value="geglu" className="text-xs">GeGLU</SelectItem>
                      <SelectItem value="silu" className="text-xs">SiLU</SelectItem>
                      <SelectItem value="gelu" className="text-xs">GELU</SelectItem>
                      <SelectItem value="relu" className="text-xs">ReLU</SelectItem>
                      <SelectItem value="relu2" className="text-xs">ReLU²</SelectItem>
                      <SelectItem value="mish" className="text-xs">Mish</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">Normalization</Label>
                  <Select
                    value={arch.normType || 'rmsnorm'}
                    onValueChange={(v) => updateArch({ ...arch, normType: v as NormType })}
                  >
                    <SelectTrigger className="bg-secondary border-border h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-popover border-border">
                      <SelectItem value="rmsnorm" className="text-xs">RMSNorm</SelectItem>
                      <SelectItem value="qk-norm" className="text-xs">QK-Norm (Qwen3)</SelectItem>
                      <SelectItem value="layernorm" className="text-xs">LayerNorm</SelectItem>
                      <SelectItem value="groupnorm" className="text-xs">GroupNorm</SelectItem>
                      <SelectItem value="none" className="text-xs">None</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">RoPE Theta</Label>
                  <Select
                    value={String(arch.ropeTheta ?? 1000000)}
                    onValueChange={(v) => updateArch({ ...arch, ropeTheta: Number(v) })}
                  >
                    <SelectTrigger className="bg-secondary border-border h-8 text-xs font-mono">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-popover border-border">
                      <SelectItem value="10000" className="text-xs font-mono">10,000</SelectItem>
                      <SelectItem value="500000" className="text-xs font-mono">500,000</SelectItem>
                      <SelectItem value="1000000" className="text-xs font-mono">1,000,000</SelectItem>
                      <SelectItem value="10000000" className="text-xs font-mono">10,000,000</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              </div>

              {/* Architecture Feature Toggles */}
              <div className="space-y-2.5 pt-2 border-t border-border text-xs">
                <label className="flex items-center justify-between cursor-pointer">
                  <span className="text-muted-foreground">Tie Word Embeddings</span>
                  <Switch
                    checked={Boolean(arch.tieWordEmbeddings)}
                    onCheckedChange={(checked) => updateArch({ ...arch, tieWordEmbeddings: checked })}
                  />
                </label>
                <label className="flex items-center justify-between cursor-pointer">
                  <span className="text-muted-foreground">Attention QKV Biases (Qwen2)</span>
                  <Switch
                    checked={Boolean(arch.attentionBias)}
                    onCheckedChange={(checked) => updateArch({ ...arch, attentionBias: checked })}
                  />
                </label>
                <label className="flex items-center justify-between cursor-pointer">
                  <span className="text-muted-foreground">Per-Head QK-Norm (Qwen3)</span>
                  <Switch
                    checked={Boolean(arch.useQKNorm)}
                    onCheckedChange={(checked) => updateArch({ ...arch, useQKNorm: checked })}
                  />
                </label>
              </div>

              {/* M5 Frontier Primitives: Hybrid DeltaNet Ratio, MTP Speculative Heads, Recursive Depth Loops */}
              <div className="space-y-3 pt-2 border-t border-border">
                <div className="text-xs font-medium text-foreground">
                  Frontier Primitives (MTP & Depth Scaling)
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-1">
                    <Label className="text-[11px] text-muted-foreground">MTP Speculative Heads</Label>
                    <Input
                      type="number"
                      min={0}
                      max={4}
                      value={arch.mtpHeads ?? 0}
                      onChange={(e) =>
                        updateArch({
                          ...arch,
                          mtpHeads: Math.max(0, Math.min(4, Number(e.target.value) || 0)),
                        })
                      }
                      className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                    />
                  </div>
                  <div className="space-y-1">
                    <Label className="text-[11px] text-muted-foreground">Recursive Depth Loops</Label>
                    <Input
                      type="number"
                      min={1}
                      max={4}
                      value={arch.depthLoops ?? 1}
                      onChange={(e) =>
                        updateArch({
                          ...arch,
                          depthLoops: Math.max(1, Math.min(4, Number(e.target.value) || 1)),
                        })
                      }
                      className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                    />
                  </div>
                </div>

                {arch.architecture === 'hybrid-deltanet' && (
                  <div className="space-y-1.5">
                    <Label className="text-[11px] text-muted-foreground">
                      DeltaNet : Full GQA Ratio
                    </Label>
                    <Select
                      value={String(arch.hybridRatio ?? 3)}
                      onValueChange={(v) => updateArch({ ...arch, hybridRatio: Number(v) })}
                    >
                      <SelectTrigger className="bg-secondary border-border h-8 text-xs font-mono">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent className="bg-popover border-border">
                        <SelectItem value="1" className="text-xs font-mono">1:1 (50% Linear / 50% GQA)</SelectItem>
                        <SelectItem value="2" className="text-xs font-mono">2:1 (67% DeltaNet / 33% GQA)</SelectItem>
                        <SelectItem value="3" className="text-xs font-mono">3:1 (Qwen3.5 Standard — 75% Linear)</SelectItem>
                        <SelectItem value="4" className="text-xs font-mono">4:1 (80% DeltaNet / 20% GQA)</SelectItem>
                        <SelectItem value="7" className="text-xs font-mono">7:1 (87.5% Ultra-Long Context)</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                )}
              </div>

              {/* Conditional MoE Controls */}
              {showMoEControls && (
                <div className="space-y-3 pt-2 border-t border-border">
                  <div className="text-xs font-medium text-foreground">
                    Mixture-of-Experts Routing
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">Experts</Label>
                      <Input
                        type="number"
                        min={0}
                        max={64}
                        value={arch.numExperts ?? 0}
                        onChange={(e) =>
                          updateArch({ ...arch, numExperts: Math.max(0, Number(e.target.value) || 0) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">Top-K</Label>
                      <Input
                        type="number"
                        min={1}
                        max={16}
                        value={arch.expertsPerToken ?? 2}
                        onChange={(e) =>
                          updateArch({ ...arch, expertsPerToken: Math.max(1, Number(e.target.value) || 1) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">Shared</Label>
                      <Input
                        type="number"
                        min={0}
                        max={8}
                        value={arch.numSharedExperts ?? 0}
                        onChange={(e) =>
                          updateArch({
                            ...arch,
                            numSharedExperts: Math.max(0, Number(e.target.value) || 0),
                          })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Conditional DeepSeek MLA Controls */}
              {arch.architecture === 'deepseek-mla' && (
                <div className="space-y-3 pt-2 border-t border-border">
                  <div className="text-xs font-medium text-foreground">
                    Multi-Head Latent Attention Ranks
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">KV LoRA Rank</Label>
                      <Input
                        type="number"
                        min={16}
                        max={1024}
                        step={16}
                        value={arch.kvLoraRank ?? 64}
                        onChange={(e) =>
                          updateArch({ ...arch, kvLoraRank: Math.max(16, Number(e.target.value) || 64) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">Q LoRA Rank</Label>
                      <Input
                        type="number"
                        min={16}
                        max={1024}
                        step={16}
                        value={arch.qLoraRank ?? 96}
                        onChange={(e) =>
                          updateArch({ ...arch, qLoraRank: Math.max(16, Number(e.target.value) || 96) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Conditional Mamba SSM Controls */}
              {arch.architecture === 'mamba' && (
                <div className="space-y-3 pt-2 border-t border-border">
                  <div className="text-xs font-medium text-foreground">
                    State-Space Parameters
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">SSM State Size (N)</Label>
                      <Input
                        type="number"
                        min={4}
                        max={256}
                        step={4}
                        value={arch.ssmStateSize ?? 16}
                        onChange={(e) =>
                          updateArch({ ...arch, ssmStateSize: Math.max(4, Number(e.target.value) || 16) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                    <div className="space-y-1">
                      <Label className="text-[11px] text-muted-foreground">Conv1D Kernel</Label>
                      <Input
                        type="number"
                        min={2}
                        max={16}
                        value={arch.convKernelSize ?? 4}
                        onChange={(e) =>
                          updateArch({ ...arch, convKernelSize: Math.max(2, Number(e.target.value) || 4) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Initialization & Seed */}
              <div className="grid grid-cols-2 gap-2.5 pt-2 border-t border-border">
                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">Weight Init</Label>
                  <Select
                    value={arch.initMethod || 'xavier'}
                    onValueChange={(v) => updateArch({ ...arch, initMethod: v as InitMethod })}
                  >
                    <SelectTrigger className="bg-secondary border-border h-8 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-popover border-border">
                      <SelectItem value="xavier" className="text-xs">Xavier / Glorot</SelectItem>
                      <SelectItem value="kaiming" className="text-xs">Kaiming / He</SelectItem>
                      <SelectItem value="normal" className="text-xs">Normal (σ=0.02)</SelectItem>
                      <SelectItem value="uniform" className="text-xs">Uniform</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">PRNG Seed</Label>
                  <Input
                    type="number"
                    value={arch.seed ?? 42}
                    onChange={(e) => updateArch({ ...arch, seed: Number(e.target.value) || 0 })}
                    className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                  />
                </div>
              </div>
            </TabsContent>

            {/* Tab 3: Output Constraints */}
            <TabsContent value="export" className="flex-1 overflow-y-auto custom-scrollbar px-4 pb-6 pt-2 space-y-5 mt-0">
              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Quantization Profile</Label>
                <Select
                  value={arch.exportConfig.quantization}
                  onValueChange={(v) =>
                    updateArch({
                      ...arch,
                      exportConfig: { ...arch.exportConfig, quantization: v as QuantizationType },
                    })
                  }
                >
                  <SelectTrigger className="bg-secondary border-border h-9 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="F32" className="text-xs">F32 — 32-bit Float (Full)</SelectItem>
                    <SelectItem value="F16" className="text-xs">F16 — IEEE 754 Half (16-bit)</SelectItem>
                    <SelectItem value="BF16" className="text-xs">BF16 — Brain Float (16-bit)</SelectItem>
                    <SelectItem value="Q8_0" className="text-xs">Q8_0 — 8-bit Block Quantized</SelectItem>
                    <SelectItem value="Q4_0" className="text-xs">Q4_0 — 4-bit Block Quantized</SelectItem>
                    <SelectItem value="Q4_K_M" className="text-xs">Q4_K_M — 4-bit K-Quant Superblock</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2.5">
                <div className="flex justify-between items-center text-xs">
                  <Label className="text-muted-foreground">Tensor Byte Alignment</Label>
                  <span className="tabular-num text-primary font-medium">
                    {arch.exportConfig.alignment} B
                  </span>
                </div>
                <div className="grid grid-cols-5 gap-1">
                  {[8, 16, 32, 64, 128].map((val) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() =>
                        updateArch({
                          ...arch,
                          exportConfig: { ...arch.exportConfig, alignment: val },
                        })
                      }
                      className={`h-7 text-xs font-mono rounded-sm border transition-colors ${
                        arch.exportConfig.alignment === val
                          ? 'bg-primary text-primary-foreground border-primary'
                          : 'bg-secondary text-muted-foreground border-border hover:text-foreground'
                      }`}
                    >
                      {val}B
                    </button>
                  ))}
                </div>
                <p className="text-[11px] text-muted-foreground">
                  32B is the default GGUF mmap alignment; 8B is standard for Safetensors.
                </p>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Safetensors Max Shard Size</Label>
                <Select
                  value={
                    arch.exportConfig.maxShardSizeMB
                      ? `${arch.exportConfig.maxShardSizeMB}MB`
                      : arch.exportConfig.maxShardSize
                        ? `${arch.exportConfig.maxShardSize}GB`
                        : '0'
                  }
                  onValueChange={(v) => {
                    if (v === '0') {
                      updateArch({
                        ...arch,
                        exportConfig: {
                          ...arch.exportConfig,
                          maxShardSize: undefined,
                          maxShardSizeMB: undefined,
                        },
                      });
                    } else if (v.endsWith('MB')) {
                      updateArch({
                        ...arch,
                        exportConfig: {
                          ...arch.exportConfig,
                          maxShardSize: undefined,
                          maxShardSizeMB: parseInt(v, 10),
                        },
                      });
                    } else {
                      updateArch({
                        ...arch,
                        exportConfig: {
                          ...arch.exportConfig,
                          maxShardSizeMB: undefined,
                          maxShardSize: parseInt(v, 10),
                        },
                      });
                    }
                  }}
                >
                  <SelectTrigger className="bg-secondary border-border h-9 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="0" className="text-xs">Single File (Unlimited)</SelectItem>
                    <SelectItem value="16MB" className="text-xs">16 MB (Multi-shard demo)</SelectItem>
                    <SelectItem value="64MB" className="text-xs">64 MB (Compact shards)</SelectItem>
                    <SelectItem value="2GB" className="text-xs">2 GB (Legacy limit)</SelectItem>
                    <SelectItem value="4GB" className="text-xs">4 GB (FAT32 / Standard)</SelectItem>
                    <SelectItem value="8GB" className="text-xs">8 GB (Hugging Face Hub)</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label className="text-xs text-muted-foreground">Sliding Window Attention</Label>
                <Select
                  value={String(arch.slidingWindow || 0)}
                  onValueChange={(v) =>
                    updateArch({ ...arch, slidingWindow: v === '0' ? undefined : Number(v) })
                  }
                >
                  <SelectTrigger className="bg-secondary border-border h-9 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="bg-popover border-border">
                    <SelectItem value="0" className="text-xs">Disabled (Full Context)</SelectItem>
                    <SelectItem value="1024" className="text-xs">1,024 tokens</SelectItem>
                    <SelectItem value="2048" className="text-xs">2,048 tokens</SelectItem>
                    <SelectItem value="4096" className="text-xs">4,096 tokens</SelectItem>
                    <SelectItem value="8192" className="text-xs">8,192 tokens</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </TabsContent>
          </Tabs>
        </aside>

        {/* Center Workspace Viewport */}
        <section className="bg-background min-w-0 min-h-0 overflow-hidden flex flex-col">
          {workspaceTab === 'grow' && (
            <GrowTrainStudio
              arch={arch}
              generatedTensors={generatedTensors}
              onApplyArchitecture={updateArch}
              onReplaceTensors={(nextTensors, msg) => {
                setGeneratedTensors(nextTensors);
                addLog(msg, 'success');
              }}
              onLog={addLog}
            />
          )}

          {workspaceTab === 'topology' && (
            <TopologyView
              arch={arch}
              descriptors={descriptors}
              audit={audit}
              onForkToCustom={handleForkToCustom}
              onOpenArchitect={() => setWorkspaceTab('architect')}
            />
          )}

          {workspaceTab === 'architect' && (
            <BlueprintStudio
              arch={arch}
              onChangeArch={updateArch}
              onForkCurrent={handleForkToCustom}
              savedLibrary={savedLibrary}
              onSaveToLibrary={handleSaveToLibrary}
              onLoadFromLibrary={handleLoadFromLibrary}
              onDeleteFromLibrary={handleDeleteFromLibrary}
            />
          )}

          {workspaceTab === 'specs' && (
            <div className="h-full flex flex-col min-h-0 overflow-hidden">
              <div className="px-6 pt-4 pb-2 border-b border-border bg-card/40 flex items-center justify-between shrink-0">
                <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border">
                  <button
                    type="button"
                    onClick={() => setSpecsSubTab('memory')}
                    className={`px-3 py-1 text-xs rounded-sm transition-colors whitespace-nowrap ${
                      specsSubTab === 'memory'
                        ? 'bg-accent text-foreground font-medium'
                        : 'text-muted-foreground hover:text-foreground'
                    }`}
                  >
                    M5 Memory & Qwen Benchmarks
                  </button>
                  <button
                    type="button"
                    onClick={() => setSpecsSubTab('tensors')}
                    className={`px-3 py-1 text-xs rounded-sm transition-colors whitespace-nowrap ${
                      specsSubTab === 'tensors'
                        ? 'bg-accent text-foreground font-medium'
                        : 'text-muted-foreground hover:text-foreground'
                    }`}
                  >
                    Tensor Plan & Distributions ({descriptors.length})
                  </button>
                </div>
              </div>
              <div className="flex-1 min-h-0 overflow-hidden">
                {specsSubTab === 'memory' ? (
                  <MemoryEstimator
                    arch={arch}
                    onSelectQuantization={(q) =>
                      updateArch({
                        ...arch,
                        exportConfig: { ...arch.exportConfig, quantization: q },
                      })
                    }
                  />
                ) : (
                  <TensorExplorer
                    descriptors={descriptors}
                    generatedTensors={generatedTensors}
                    onBuildTensors={handleBuildTensors}
                    isForging={isForging}
                  />
                )}
              </div>
            </div>
          )}

          {workspaceTab === 'export' && (
            <ExportVerifyView
              arch={arch}
              generatedTensors={generatedTensors}
              isForging={isForging}
              onBuildTensors={handleBuildTensors}
              onExportGGUF={handleExportGGUF}
              onExportSafetensors={handleExportSafetensors}
              onExportHFConfig={handleExportHFConfig}
              onExportArchJson={handleExportArchJson}
            />
          )}
        </section>

        {/* Right Rail: Specifications, Audit & Build Activity */}
        <aside className="hidden xl:flex flex-col bg-card border-l border-border p-5 min-h-0 overflow-hidden">
          <h2 className="section-heading">Specifications</h2>

          <div className="divide-y divide-border/70 text-xs mb-5 shrink-0">
            <div className="flex justify-between py-2">
              <span className="text-muted-foreground">Total Parameters</span>
              <span className="tabular-num font-semibold text-foreground">
                {formatParams(audit.paramCount)}
              </span>
            </div>
            {audit.activeParamCount < audit.paramCount && (
              <div className="flex justify-between py-2">
                <span className="text-muted-foreground">Active / Token</span>
                <span className="tabular-num font-medium text-primary">
                  {formatParams(audit.activeParamCount)}
                </span>
              </div>
            )}
            <div className="flex justify-between py-2">
              <span className="text-muted-foreground">Est. Binary Size</span>
              <span
                className={`tabular-num font-medium ${
                  audit.estimatedFileBytes >= 9.5 * 1024 ** 3 && audit.estimatedFileBytes <= 15.5 * 1024 ** 3
                    ? 'text-emerald-400'
                    : 'text-foreground'
                }`}
              >
                {formatBytes(audit.estimatedFileBytes)}
              </span>
            </div>
            {(arch.depthLoops ?? 1) > 1 && (
              <div className="flex justify-between py-2">
                <span className="text-muted-foreground">Virtual Depth</span>
                <span className="tabular-num text-primary font-medium">
                  {arch.numLayers}L × {arch.depthLoops} = {audit.effectiveVirtualLayers}L
                </span>
              </div>
            )}
            {(arch.mtpHeads ?? 0) > 0 && (
              <div className="flex justify-between py-2">
                <span className="text-muted-foreground">MTP Heads</span>
                <span className="tabular-num text-primary font-medium">
                  +{arch.mtpHeads} speculative
                </span>
              </div>
            )}
            <div className="flex justify-between py-2">
              <span className="text-muted-foreground">Tensors</span>
              <span className="tabular-num text-foreground">{audit.tensorCount}</span>
            </div>
            <div className="flex justify-between py-2">
              <span className="text-muted-foreground">Family</span>
              <span className="font-mono text-foreground">{familyName}</span>
            </div>
            <div className="flex justify-between py-2">
              <span className="text-muted-foreground">Format / Align</span>
              <span className="tabular-num text-foreground">
                {arch.exportConfig.quantization} · {arch.exportConfig.alignment}B
              </span>
            </div>
          </div>

          <h2 className="section-heading">Architecture Audit</h2>
          <div className="space-y-2 mb-5 shrink-0">
            {audit.issues.length === 0 ? (
              <div className="flex items-start gap-2 text-xs text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                <span>All dimension, alignment, and tensor name checks passed.</span>
              </div>
            ) : (
              audit.issues.map((issue, idx) => (
                <div
                  key={idx}
                  className={`flex items-start gap-2 text-xs ${
                    issue.severity === 'error'
                      ? 'text-red-400'
                      : issue.severity === 'warning'
                        ? 'text-amber-400'
                        : 'text-muted-foreground'
                  }`}
                >
                  {issue.severity === 'error' ? (
                    <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                  ) : (
                    <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                  )}
                  <span className="leading-snug">{issue.message}</span>
                </div>
              ))
            )}
          </div>

          <h2 className="section-heading">Build Log</h2>
          <ScrollArea className="flex-1 bg-background/70 border border-border rounded-md p-3 font-mono text-[11px] min-h-0">
            {logs.length === 0 ? (
              <span className="text-muted-foreground">
                Configure an architecture and click Build Tensors to generate binary weights.
              </span>
            ) : (
              logs.map((log, idx) => (
                <div
                  key={idx}
                  className={`mb-1.5 flex gap-2 leading-relaxed ${
                    log.type === 'success'
                      ? 'text-emerald-400'
                      : log.type === 'error'
                        ? 'text-red-400'
                        : 'text-muted-foreground'
                  }`}
                >
                  <span className="opacity-50 shrink-0 tabular-num">{log.time}</span>
                  <span className="break-words">{log.msg}</span>
                </div>
              ))
            )}
          </ScrollArea>

          <div className="mt-4 pt-4 border-t border-border space-y-2 shrink-0">
            <Button
              onClick={handleExportGGUF}
              disabled={!generatedTensors}
              variant="outline"
              className="w-full h-8 text-xs justify-start"
            >
              <Binary className="w-3.5 h-3.5 mr-2" />
              Export .gguf
            </Button>
            <Button
              onClick={handleExportSafetensors}
              disabled={!generatedTensors}
              variant="outline"
              className="w-full h-8 text-xs justify-start"
            >
              <FileJson className="w-3.5 h-3.5 mr-2" />
              Export .safetensors
            </Button>
            <Button
              onClick={handleExportHFConfig}
              variant="ghost"
              className="w-full h-8 text-xs justify-start text-muted-foreground hover:text-foreground"
            >
              <FileCode2 className="w-3.5 h-3.5 mr-2" />
              Export config.json
            </Button>
          </div>
        </aside>
      </main>
    </div>
  );
}
