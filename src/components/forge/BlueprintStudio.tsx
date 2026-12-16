import React, { useEffect, useRef, useState } from 'react';
import {
  Plus,
  Trash2,
  ArrowUp,
  ArrowDown,
  Copy,
  Upload,
  Download,
  Save,
  GitFork,
  Code2,
  SlidersHorizontal,
  BookMarked,
  Check,
  AlertCircle,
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
  ActivationType,
  ConnectionPattern,
  CustomDimension,
  CustomMetadataEntry,
  LayerDefinition,
  LayerType,
  ModelArchitecture,
  ModelBlueprint,
} from '@/lib/forge/types';
import { BLUEPRINT_TEMPLATES } from '@/lib/forge/presets';
import { resolveSymbolicShape } from '@/lib/forge/generator';
import { SavedArchitectureRecord } from '@/lib/forge/storage';

interface BlueprintStudioProps {
  arch: ModelArchitecture;
  onChangeArch: (next: ModelArchitecture) => void;
  onForkCurrent: () => void;
  savedLibrary: SavedArchitectureRecord[];
  onSaveToLibrary: () => void;
  onLoadFromLibrary: (record: SavedArchitectureRecord) => void;
  onDeleteFromLibrary: (id: string) => void;
}

const LAYER_TYPES: LayerType[] = [
  'embedding',
  'attention',
  'deltanet',
  'mlp',
  'moe',
  'ssm',
  'conv1d',
  'router',
  'memory',
  'mtp',
  'norm',
  'linear',
  'custom',
];

const ACTIVATIONS: ActivationType[] = [
  'none',
  'swiglu',
  'geglu',
  'silu',
  'gelu',
  'relu',
  'relu2',
  'mish',
  'tanh',
  'sigmoid',
];

const CONNECTIONS: ConnectionPattern[] = [
  'sequential',
  'residual',
  'parallel',
  'gqa',
  'recurrent',
  'memory-gate',
  'skip',
];

const BUILTIN_SYMBOLS = [
  'vocabSize',
  'hiddenSize',
  'intermediateSize',
  'qDim',
  'kvDim',
  'headDim',
  'numExperts',
  'kvLoraRank',
  'ssmStateSize',
];

function parseShapeInput(raw: string): (string | number)[] {
  return raw
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean)
    .map((token) => (/^\d+$/.test(token) ? Number(token) : token));
}

export function BlueprintStudio({
  arch,
  onChangeArch,
  onForkCurrent,
  savedLibrary,
  onSaveToLibrary,
  onLoadFromLibrary,
  onDeleteFromLibrary,
}: BlueprintStudioProps) {
  const [mode, setMode] = useState<'builder' | 'json' | 'templates'>('builder');
  const [jsonScope, setJsonScope] = useState<'blueprint' | 'full'>('blueprint');
  const [jsonDraft, setJsonDraft] = useState('');
  const [jsonError, setJsonError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeBlueprint: ModelBlueprint = arch.blueprint || BLUEPRINT_TEMPLATES['qwen3-qknorm'].blueprint;

  useEffect(() => {
    const target = jsonScope === 'blueprint' ? activeBlueprint : arch;
    setJsonDraft(JSON.stringify(target, null, 2));
    setJsonError(null);
  }, [arch, activeBlueprint, jsonScope]);

  const updateBlueprint = (nextBlueprint: ModelBlueprint, activateCustom = true) => {
    onChangeArch({
      ...arch,
      architecture: activateCustom ? 'custom' : arch.architecture,
      blueprint: nextBlueprint,
    });
  };

  const updateLayer = (index: number, patch: Partial<LayerDefinition>) => {
    const nextLayers = activeBlueprint.layers.map((layer, idx) =>
      idx === index ? { ...layer, ...patch } : layer
    );
    updateBlueprint({ ...activeBlueprint, layers: nextLayers });
  };

  const addLayer = () => {
    const nextLayer: LayerDefinition = {
      id: `layer_${Date.now().toString(36)}`,
      name: 'model.layers.{i}.custom_proj.weight',
      type: 'linear',
      shape: ['hiddenSize', 'hiddenSize'],
      repeat: 'per-layer',
      activation: 'silu',
      connection: 'residual',
      quantizable: true,
    };
    updateBlueprint({
      ...activeBlueprint,
      layers: [...activeBlueprint.layers, nextLayer],
    });
  };

  const duplicateLayer = (index: number) => {
    const src = activeBlueprint.layers[index];
    const copy: LayerDefinition = {
      ...src,
      id: `layer_${Date.now().toString(36)}`,
      name: src.name.replace(/\.weight$/, '_copy.weight'),
    };
    const nextLayers = [...activeBlueprint.layers];
    nextLayers.splice(index + 1, 0, copy);
    updateBlueprint({ ...activeBlueprint, layers: nextLayers });
  };

  const moveLayer = (index: number, dir: -1 | 1) => {
    const target = index + dir;
    if (target < 0 || target >= activeBlueprint.layers.length) return;
    const nextLayers = [...activeBlueprint.layers];
    const [moved] = nextLayers.splice(index, 1);
    nextLayers.splice(target, 0, moved);
    updateBlueprint({ ...activeBlueprint, layers: nextLayers });
  };

  const removeLayer = (index: number) => {
    updateBlueprint({
      ...activeBlueprint,
      layers: activeBlueprint.layers.filter((_, idx) => idx !== index),
    });
  };

  const addCustomDimension = () => {
    const existing = activeBlueprint.customDimensions || [];
    const next: CustomDimension = {
      key: `customDim${existing.length + 1}`,
      value: 128,
    };
    updateBlueprint({
      ...activeBlueprint,
      customDimensions: [...existing, next],
    });
  };

  const updateCustomDimension = (index: number, patch: Partial<CustomDimension>) => {
    const existing = activeBlueprint.customDimensions || [];
    updateBlueprint({
      ...activeBlueprint,
      customDimensions: existing.map((d, idx) => (idx === index ? { ...d, ...patch } : d)),
    });
  };

  const removeCustomDimension = (index: number) => {
    const existing = activeBlueprint.customDimensions || [];
    updateBlueprint({
      ...activeBlueprint,
      customDimensions: existing.filter((_, idx) => idx !== index),
    });
  };

  const addCustomMetadata = () => {
    const existing = activeBlueprint.customMetadata || [];
    const next: CustomMetadataEntry = {
      key: 'experimental.feature',
      value: 'enabled',
      type: 'string',
    };
    updateBlueprint({
      ...activeBlueprint,
      customMetadata: [...existing, next],
    });
  };

  const updateCustomMetadata = (index: number, patch: Partial<CustomMetadataEntry>) => {
    const existing = activeBlueprint.customMetadata || [];
    updateBlueprint({
      ...activeBlueprint,
      customMetadata: existing.map((m, idx) => (idx === index ? { ...m, ...patch } : m)),
    });
  };

  const removeCustomMetadata = (index: number) => {
    const existing = activeBlueprint.customMetadata || [];
    updateBlueprint({
      ...activeBlueprint,
      customMetadata: existing.filter((_, idx) => idx !== index),
    });
  };

  const applyJsonDraft = (raw: string) => {
    setJsonDraft(raw);
    try {
      const parsed = JSON.parse(raw);
      if (jsonScope === 'blueprint') {
        if (Array.isArray(parsed)) {
          // Allow pasting a raw layers array directly
          updateBlueprint({ ...activeBlueprint, layers: parsed });
          setJsonError(null);
          return;
        }
        if (!parsed || !Array.isArray(parsed.layers)) {
          setJsonError('Blueprint JSON must contain a "layers" array.');
          return;
        }
        updateBlueprint(parsed as ModelBlueprint);
        setJsonError(null);
      } else {
        if (!parsed || typeof parsed !== 'object' || !parsed.name || !parsed.hiddenSize) {
          setJsonError('Full architecture JSON must include "name" and "hiddenSize".');
          return;
        }
        onChangeArch({
          ...arch,
          ...parsed,
          exportConfig: { ...arch.exportConfig, ...(parsed.exportConfig || {}) },
        });
        setJsonError(null);
      }
    } catch (err) {
      setJsonError(err instanceof Error ? err.message : 'Invalid JSON syntax');
    }
  };

  const handleImportJsonFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (Array.isArray(parsed)) {
        updateBlueprint({ ...activeBlueprint, layers: parsed });
        toast.success(`Imported ${parsed.length} layers from ${file.name}`);
      } else if (parsed.layers && Array.isArray(parsed.layers)) {
        updateBlueprint(parsed as ModelBlueprint);
        toast.success(`Imported blueprint from ${file.name}`);
      } else if (parsed.hiddenSize && parsed.name) {
        onChangeArch({
          ...arch,
          ...parsed,
          exportConfig: { ...arch.exportConfig, ...(parsed.exportConfig || {}) },
        });
        toast.success(`Imported architecture "${parsed.name}"`);
      } else {
        toast.error('JSON does not match a Model Forge blueprint or architecture schema.');
      }
    } catch {
      toast.error('Failed to parse JSON file.');
    } finally {
      e.target.value = '';
    }
  };

  const handleExportJson = () => {
    const payload = jsonScope === 'blueprint' ? activeBlueprint : arch;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${arch.name}-${jsonScope}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success(`Exported ${arch.name}-${jsonScope}.json`);
  };

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(jsonDraft);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
      toast.success('Copied JSON schema to clipboard');
    } catch {
      toast.error('Clipboard copy unavailable.');
    }
  };

  return (
    <div className="h-full flex flex-col overflow-hidden p-6 gap-4">
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        className="hidden"
        onChange={handleImportJsonFile}
      />

      {/* Top Studio Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-border shrink-0">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            Architecture Creator & Experimental Studio
          </h1>
          <p className="text-xs text-muted-foreground mt-0.5">
            {arch.architecture === 'custom'
              ? `Editing active custom architecture "${activeBlueprint.customFamilyName || 'custom'}"`
              : `Viewing built-in "${arch.architecture}" family — edit any layer below or fork to activate custom mode.`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border">
            <button
              type="button"
              onClick={() => setMode('builder')}
              className={`px-2.5 py-1 text-xs rounded-sm flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                mode === 'builder'
                  ? 'bg-accent text-foreground font-medium'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              Visual Builder
            </button>
            <button
              type="button"
              onClick={() => setMode('json')}
              className={`px-2.5 py-1 text-xs rounded-sm flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                mode === 'json'
                  ? 'bg-accent text-foreground font-medium'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              <Code2 className="w-3.5 h-3.5" />
              JSON Schema
            </button>
            <button
              type="button"
              onClick={() => setMode('templates')}
              className={`px-2.5 py-1 text-xs rounded-sm flex items-center gap-1.5 transition-colors whitespace-nowrap ${
                mode === 'templates'
                  ? 'bg-accent text-foreground font-medium'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              <BookMarked className="w-3.5 h-3.5" />
              Templates & Library ({savedLibrary.length})
            </button>
          </div>

          <Button variant="outline" size="sm" onClick={onSaveToLibrary} className="h-8 text-xs whitespace-nowrap">
            <Save className="w-3.5 h-3.5 mr-1.5" />
            Save
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => fileInputRef.current?.click()}
            className="h-8 text-xs whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5 mr-1.5" />
            Import JSON
          </Button>
        </div>
      </div>

      {/* Mode 1: Visual Layer & Experimental Schema Builder */}
      {mode === 'builder' && (
        <div className="flex-1 overflow-y-auto custom-scrollbar space-y-6 pr-1">
          {arch.architecture !== 'custom' && (
            <div className="border border-primary/40 bg-primary/5 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs text-foreground">
                Currently using the built-in <span className="font-mono font-medium">{arch.architecture}</span>{' '}
                generator. Fork it into a custom blueprint to add, remove, or invent experimental layers.
              </div>
              <Button size="sm" onClick={onForkCurrent} className="h-8 text-xs whitespace-nowrap">
                <GitFork className="w-3.5 h-3.5 mr-1.5" />
                Fork {arch.architecture} to Blueprint
              </Button>
            </div>
          )}

          {/* Custom Family Identity + Symbolic Variables */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="border border-border rounded-lg bg-card p-4 space-y-3">
              <div className="text-xs font-semibold text-foreground">
                Experimental Family Identity
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">Architecture Family ID</Label>
                  <Input
                    value={activeBlueprint.customFamilyName || ''}
                    placeholder="e.g. qwen3-hybrid, titans-v2, rwkv7"
                    onChange={(e) =>
                      updateBlueprint({ ...activeBlueprint, customFamilyName: e.target.value })
                    }
                    className="h-8 text-xs font-mono bg-secondary border-border"
                  />
                </div>
                <div className="space-y-1.5">
                  <Label className="text-xs text-muted-foreground">Architecture Notes</Label>
                  <Input
                    value={activeBlueprint.description || ''}
                    placeholder="Brief description for config.json"
                    onChange={(e) =>
                      updateBlueprint({ ...activeBlueprint, description: e.target.value })
                    }
                    className="h-8 text-xs bg-secondary border-border"
                  />
                </div>
              </div>
              <p className="text-[11px] text-muted-foreground">
                Written directly to GGUF <span className="font-mono">general.architecture</span> and Hugging Face{' '}
                <span className="font-mono">model_type</span>.
              </p>
            </div>

            <div className="border border-border rounded-lg bg-card p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-foreground">
                  Custom Symbolic Dimensions
                </span>
                <Button variant="outline" size="sm" onClick={addCustomDimension} className="h-7 text-xs">
                  <Plus className="w-3 h-3 mr-1" />
                  Add Variable
                </Button>
              </div>
              {(activeBlueprint.customDimensions || []).length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  Define custom variables (e.g. <span className="font-mono">memoryDim = 128</span>) to use inside any tensor shape.
                </p>
              ) : (
                <div className="space-y-2">
                  {(activeBlueprint.customDimensions || []).map((dim, idx) => (
                    <div key={idx} className="grid grid-cols-[1fr_96px_32px] gap-2 items-center">
                      <Input
                        value={dim.key}
                        onChange={(e) => updateCustomDimension(idx, { key: e.target.value })}
                        placeholder="variableName"
                        className="h-8 text-xs font-mono bg-secondary border-border"
                      />
                      <Input
                        type="number"
                        min={1}
                        value={dim.value}
                        onChange={(e) =>
                          updateCustomDimension(idx, { value: Math.max(1, Number(e.target.value) || 1) })
                        }
                        className="h-8 text-xs font-mono tabular-num bg-secondary border-border"
                      />
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => removeCustomDimension(idx)}
                        className="h-8 w-8 p-0 text-muted-foreground hover:text-red-400"
                        aria-label="Remove dimension"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </Button>
                    </div>
                  ))}
                </div>
              )}
              <div className="text-[11px] text-muted-foreground">
                Built-in symbols:{' '}
                <span className="font-mono text-foreground/75">{BUILTIN_SYMBOLS.join(', ')}</span>
              </div>
            </div>
          </div>

          {/* Layer Definitions List */}
          <div className="border border-border rounded-lg bg-card overflow-hidden">
            <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-xs font-semibold text-foreground">
                  Layer Definitions ({activeBlueprint.layers.length})
                </span>
                <span className="text-xs text-muted-foreground ml-2">
                  Use <span className="font-mono">{'{i}'}</span> for layer index and{' '}
                  <span className="font-mono">{'{e}'}</span> for expert index
                </span>
              </div>
              <Button size="sm" onClick={addLayer} className="h-7 text-xs">
                <Plus className="w-3.5 h-3.5 mr-1" />
                Add Layer
              </Button>
            </div>

            <div className="divide-y divide-border/70">
              {activeBlueprint.layers.map((layer, idx) => {
                const resolved = resolveSymbolicShape(layer.shape, arch);
                return (
                  <div key={layer.id || idx} className="p-3.5 space-y-2.5 hover:bg-secondary/20 transition-colors">
                    <div className="grid grid-cols-1 md:grid-cols-[1.6fr_120px_115px_1fr] gap-2.5 items-center">
                      <Input
                        value={layer.name}
                        onChange={(e) => updateLayer(idx, { name: e.target.value })}
                        placeholder="model.layers.{i}.proj.weight"
                        className="h-8 text-xs font-mono bg-secondary border-border"
                      />

                      <Select
                        value={layer.type}
                        onValueChange={(v) => updateLayer(idx, { type: v as LayerType })}
                      >
                        <SelectTrigger className="h-8 text-xs bg-secondary border-border">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent className="bg-popover border-border">
                          {LAYER_TYPES.map((lt) => (
                            <SelectItem key={lt} value={lt} className="text-xs">
                              {lt}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>

                      <Select
                        value={
                          layer.repeat ||
                          (layer.name.includes('{e}')
                            ? 'per-expert'
                            : layer.name.includes('{i}')
                              ? 'per-layer'
                              : 'once')
                        }
                        onValueChange={(v) =>
                          updateLayer(idx, { repeat: v as LayerDefinition['repeat'] })
                        }
                      >
                        <SelectTrigger className="h-8 text-xs bg-secondary border-border">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent className="bg-popover border-border">
                          <SelectItem value="once" className="text-xs">
                            Once
                          </SelectItem>
                          <SelectItem value="per-layer" className="text-xs">
                            Per Layer ({'{i}'})
                          </SelectItem>
                          <SelectItem value="per-expert" className="text-xs">
                            Per Expert ({'{e}'})
                          </SelectItem>
                        </SelectContent>
                      </Select>

                      <Input
                        value={layer.shape.join(', ')}
                        onChange={(e) => updateLayer(idx, { shape: parseShapeInput(e.target.value) })}
                        placeholder="hiddenSize, hiddenSize"
                        className="h-8 text-xs font-mono bg-secondary border-border"
                      />
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div className="flex flex-wrap items-center gap-3">
                        <div className="flex items-center gap-1.5">
                          <span className="text-[11px] text-muted-foreground">Activation</span>
                          <Select
                            value={layer.activation || 'none'}
                            onValueChange={(v) => updateLayer(idx, { activation: v as ActivationType })}
                          >
                            <SelectTrigger className="h-7 w-[104px] text-[11px] bg-secondary border-border">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent className="bg-popover border-border">
                              {ACTIVATIONS.map((act) => (
                                <SelectItem key={act} value={act} className="text-xs">
                                  {act}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                        </div>

                        <div className="flex items-center gap-1.5">
                          <span className="text-[11px] text-muted-foreground">Connection</span>
                          <Select
                            value={layer.connection || 'sequential'}
                            onValueChange={(v) =>
                              updateLayer(idx, { connection: v as ConnectionPattern })
                            }
                          >
                            <SelectTrigger className="h-7 w-[114px] text-[11px] bg-secondary border-border">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent className="bg-popover border-border">
                              {CONNECTIONS.map((conn) => (
                                <SelectItem key={conn} value={conn} className="text-xs">
                                  {conn}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                        </div>

                        <label className="flex items-center gap-1.5 text-[11px] text-muted-foreground cursor-pointer">
                          <Switch
                            checked={layer.quantizable ?? (layer.type !== 'norm' && layer.shape.length >= 2)}
                            onCheckedChange={(checked) => updateLayer(idx, { quantizable: checked })}
                          />
                          <span>Quantize</span>
                        </label>

                        <span className="tabular-num text-[11px] text-muted-foreground">
                          Resolved: [{resolved.join(' × ')}]
                        </span>
                      </div>

                      <div className="flex items-center gap-1">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => moveLayer(idx, -1)}
                          disabled={idx === 0}
                          className="h-7 w-7 p-0 text-muted-foreground"
                          aria-label="Move layer up"
                        >
                          <ArrowUp className="w-3.5 h-3.5" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => moveLayer(idx, 1)}
                          disabled={idx === activeBlueprint.layers.length - 1}
                          className="h-7 w-7 p-0 text-muted-foreground"
                          aria-label="Move layer down"
                        >
                          <ArrowDown className="w-3.5 h-3.5" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => duplicateLayer(idx)}
                          className="h-7 w-7 p-0 text-muted-foreground"
                          aria-label="Duplicate layer"
                        >
                          <Copy className="w-3.5 h-3.5" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => removeLayer(idx)}
                          className="h-7 w-7 p-0 text-muted-foreground hover:text-red-400"
                          aria-label="Remove layer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </Button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Custom Experimental Metadata KVs */}
          <div className="border border-border rounded-lg bg-card p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <span className="text-xs font-semibold text-foreground">
                  Custom GGUF & Config Metadata Keys
                </span>
                <p className="text-[11px] text-muted-foreground mt-0.5">
                  Inject arbitrary experimental metadata fields into exported GGUF headers and config.json.
                </p>
              </div>
              <Button variant="outline" size="sm" onClick={addCustomMetadata} className="h-7 text-xs">
                <Plus className="w-3 h-3 mr-1" />
                Add Metadata KV
              </Button>
            </div>

            {(activeBlueprint.customMetadata || []).length > 0 && (
              <div className="space-y-2">
                {(activeBlueprint.customMetadata || []).map((entry, idx) => (
                  <div
                    key={idx}
                    className="grid grid-cols-1 sm:grid-cols-[1.3fr_1fr_96px_32px] gap-2 items-center"
                  >
                    <Input
                      value={entry.key}
                      onChange={(e) => updateCustomMetadata(idx, { key: e.target.value })}
                      placeholder="experimental.key"
                      className="h-8 text-xs font-mono bg-secondary border-border"
                    />
                    <Input
                      value={entry.value}
                      onChange={(e) => updateCustomMetadata(idx, { value: e.target.value })}
                      placeholder="value"
                      className="h-8 text-xs font-mono bg-secondary border-border"
                    />
                    <Select
                      value={entry.type}
                      onValueChange={(v) =>
                        updateCustomMetadata(idx, { type: v as CustomMetadataEntry['type'] })
                      }
                    >
                      <SelectTrigger className="h-8 text-xs bg-secondary border-border">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent className="bg-popover border-border">
                        <SelectItem value="string" className="text-xs">
                          string
                        </SelectItem>
                        <SelectItem value="number" className="text-xs">
                          number
                        </SelectItem>
                        <SelectItem value="boolean" className="text-xs">
                          boolean
                        </SelectItem>
                      </SelectContent>
                    </Select>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => removeCustomMetadata(idx)}
                      className="h-8 w-8 p-0 text-muted-foreground hover:text-red-400"
                      aria-label="Remove metadata key"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </Button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Mode 2: Live JSON Schema Input / Editor */}
      {mode === 'json' && (
        <div className="flex-1 flex flex-col gap-3 min-h-0">
          <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border">
              <button
                type="button"
                onClick={() => setJsonScope('blueprint')}
                className={`px-2.5 py-1 text-xs rounded-sm transition-colors ${
                  jsonScope === 'blueprint'
                    ? 'bg-accent text-foreground font-medium'
                    : 'text-muted-foreground hover:text-foreground'
                }`}
              >
                Blueprint Schema
              </button>
              <button
                type="button"
                onClick={() => setJsonScope('full')}
                className={`px-2.5 py-1 text-xs rounded-sm transition-colors ${
                  jsonScope === 'full'
                    ? 'bg-accent text-foreground font-medium'
                    : 'text-muted-foreground hover:text-foreground'
                }`}
              >
                Full Model Architecture
              </button>
            </div>

            <div className="flex items-center gap-2">
              <Button variant="outline" size="sm" onClick={handleCopyJson} className="h-8 text-xs">
                {copied ? <Check className="w-3.5 h-3.5 mr-1.5" /> : <Copy className="w-3.5 h-3.5 mr-1.5" />}
                {copied ? 'Copied' : 'Copy'}
              </Button>
              <Button variant="outline" size="sm" onClick={handleExportJson} className="h-8 text-xs">
                <Download className="w-3.5 h-3.5 mr-1.5" />
                Download JSON
              </Button>
            </div>
          </div>

          {jsonError && (
            <div className="border border-red-500/40 bg-red-500/10 rounded-md px-3.5 py-2 text-xs text-red-300 flex items-center gap-2 shrink-0">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span className="font-mono">{jsonError}</span>
            </div>
          )}

          <div className="flex-1 border border-border rounded-lg bg-card overflow-hidden flex flex-col min-h-0">
            <textarea
              spellCheck={false}
              value={jsonDraft}
              onChange={(e) => applyJsonDraft(e.target.value)}
              className="flex-1 w-full bg-transparent p-4 text-xs font-mono text-foreground leading-relaxed outline-none resize-none custom-scrollbar"
            />
          </div>
        </div>
      )}

      {/* Mode 3: Experimental Templates & Local Library */}
      {mode === 'templates' && (
        <div className="flex-1 overflow-y-auto custom-scrollbar space-y-6 pr-1">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold text-muted-foreground">
                Experimental & Qwen Blueprint Templates
              </h2>
              <Button variant="outline" size="sm" onClick={onForkCurrent} className="h-7 text-xs">
                <GitFork className="w-3.5 h-3.5 mr-1.5" />
                Fork Current Model into Blueprint
              </Button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {Object.entries(BLUEPRINT_TEMPLATES).map(([key, tpl]) => (
                <div
                  key={key}
                  className="border border-border rounded-lg bg-card p-4 flex flex-col justify-between gap-3"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-foreground">{tpl.label}</span>
                      <span className="text-[11px] text-muted-foreground font-mono">
                        {tpl.blueprint.layers.length} layers
                      </span>
                    </div>
                    <p className="text-xs text-muted-foreground mt-1 leading-relaxed">
                      {tpl.description}
                    </p>
                  </div>
                  <div className="flex items-center justify-between pt-2 border-t border-border/60">
                    <span className="text-[11px] font-mono text-muted-foreground">
                      family: {tpl.blueprint.customFamilyName || key}
                    </span>
                    <Button
                      variant="outline"
                      size="sm"
                      className="h-7 text-xs"
                      onClick={() => {
                        updateBlueprint(structuredClone(tpl.blueprint), true);
                        setMode('builder');
                        toast.success(`Loaded "${tpl.label}" template`);
                      }}
                    >
                      Use Template
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold text-muted-foreground">
                Saved Custom Architectures (Browser Library)
              </h2>
              <Button variant="outline" size="sm" onClick={onSaveToLibrary} className="h-7 text-xs">
                <Save className="w-3.5 h-3.5 mr-1.5" />
                Save Current Model
              </Button>
            </div>

            {savedLibrary.length === 0 ? (
              <div className="border border-dashed border-border rounded-lg p-6 text-center text-xs text-muted-foreground">
                No saved architectures yet. Click &ldquo;Save&rdquo; to store your Qwen or experimental designs locally.
              </div>
            ) : (
              <div className="divide-y divide-border border border-border rounded-lg bg-card overflow-hidden">
                {savedLibrary.map((rec) => (
                  <div
                    key={rec.id}
                    className="px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs"
                  >
                    <div>
                      <div className="font-medium text-foreground">{rec.arch.name}</div>
                      <div className="text-[11px] text-muted-foreground mt-0.5">
                        {rec.arch.blueprint?.customFamilyName || rec.arch.architecture} ·{' '}
                        {rec.arch.numLayers}L · d={rec.arch.hiddenSize} · Saved{' '}
                        {new Date(rec.savedAt).toLocaleDateString()}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <Button
                        variant="outline"
                        size="sm"
                        className="h-7 text-xs"
                        onClick={() => {
                          onLoadFromLibrary(rec);
                          setMode('builder');
                        }}
                      >
                        Load
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        className="h-7 w-7 p-0 text-muted-foreground hover:text-red-400"
                        onClick={() => onDeleteFromLibrary(rec.id)}
                        aria-label="Delete saved architecture"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
