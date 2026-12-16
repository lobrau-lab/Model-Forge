import React, { useMemo, useState } from 'react';
import { ArrowLeftRight, ArrowUpRight, Plus, Minus, Pencil, Check } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { ModelArchitecture } from '@/lib/forge/types';
import { PRESET_CATALOG } from '@/lib/forge/presets';
import { SavedArchitectureRecord } from '@/lib/forge/storage';
import { compareArchitectures, LayerDiffStatus } from '@/lib/forge/diff';
import { formatBytes, formatParams } from '@/lib/forge/memory';

interface ArchitectureDiffViewProps {
  activeArch: ModelArchitecture;
  savedLibrary: SavedArchitectureRecord[];
  onLoadIntoWorkbench: (arch: ModelArchitecture) => void;
}

const ACTIVE_SENTINEL = '__active__';

function formatSignedParams(delta: number): string {
  if (delta === 0) return '0';
  const sign = delta > 0 ? '+' : '−';
  return `${sign}${formatParams(Math.abs(delta))}`;
}

function formatSignedBytes(delta: number): string {
  if (delta === 0) return '0 B';
  const sign = delta > 0 ? '+' : '−';
  return `${sign}${formatBytes(Math.abs(delta))}`;
}

function formatSignedPct(pct: number): string {
  if (!Number.isFinite(pct) || Math.abs(pct) < 0.05) return '0.0%';
  return `${pct > 0 ? '+' : ''}${pct.toFixed(1)}%`;
}

export function ArchitectureDiffView({
  activeArch,
  savedLibrary,
  onLoadIntoWorkbench,
}: ArchitectureDiffViewProps) {
  const [selectionA, setSelectionA] = useState<string>('qwen2.5-7b-target');
  const [selectionB, setSelectionB] = useState<string>('m5-hydra-24b-a3b');
  const [changedSpecsOnly, setChangedSpecsOnly] = useState<boolean>(true);
  const [changedLayersOnly, setChangedLayersOnly] = useState<boolean>(false);

  const resolveSelection = (key: string): ModelArchitecture => {
    if (key === ACTIVE_SENTINEL) return activeArch;
    if (key.startsWith('saved:')) {
      const id = key.slice('saved:'.length);
      const found = savedLibrary.find((r) => r.id === id);
      if (found) return found.arch;
    }
    const preset = PRESET_CATALOG[key];
    if (preset) return preset.config;
    return activeArch;
  };

  const archA = useMemo(() => resolveSelection(selectionA), [selectionA, activeArch, savedLibrary]);
  const archB = useMemo(() => resolveSelection(selectionB), [selectionB, activeArch, savedLibrary]);
  const report = useMemo(() => compareArchitectures(archA, archB), [archA, archB]);

  const groupedPresets = useMemo(() => {
    const entries = Object.entries(PRESET_CATALOG);
    return [
      ['M5 Frontier (10–15 GB)', entries.filter(([, p]) => p.group === 'M5 Frontier (10–15 GB)')],
      ['Qwen', entries.filter(([, p]) => p.group === 'Qwen')],
      ['Llama & Classic', entries.filter(([, p]) => p.group === 'Llama & Classic')],
      ['Experimental & MoE', entries.filter(([, p]) => p.group === 'Experimental & MoE')],
    ] as const;
  }, []);

  const visibleSpecs = changedSpecsOnly
    ? report.specDiffs.filter((s) => s.changed)
    : report.specDiffs;

  const visibleLayers = changedLayersOnly
    ? report.layerDiffs.filter((l) => l.status !== 'unchanged')
    : report.layerDiffs;

  const handleSwap = () => {
    setSelectionA(selectionB);
    setSelectionB(selectionA);
  };

  const statusMeta = (status: LayerDiffStatus) => {
    switch (status) {
      case 'added':
        return { label: 'Added', cls: 'text-emerald-400', rowCls: 'bg-emerald-500/5', Icon: Plus };
      case 'removed':
        return { label: 'Removed', cls: 'text-red-400', rowCls: 'bg-red-500/5', Icon: Minus };
      case 'modified':
        return { label: 'Modified', cls: 'text-amber-400', rowCls: 'bg-amber-500/5', Icon: Pencil };
      default:
        return { label: 'Same', cls: 'text-muted-foreground', rowCls: '', Icon: Check };
    }
  };

  const renderPresetSelect = (
    value: string,
    onChange: (v: string) => void,
    label: string,
    targetArch: ModelArchitecture
  ) => (
    <div className="space-y-1.5 flex-1 min-w-[220px]">
      <div className="flex items-center justify-between">
        <Label className="text-xs text-muted-foreground">{label}</Label>
        <button
          type="button"
          onClick={() => {
            onLoadIntoWorkbench(structuredClone(targetArch));
            toast.success(`Loaded "${targetArch.name}" into active workbench`);
          }}
          className="text-[11px] text-primary hover:underline flex items-center gap-0.5 whitespace-nowrap"
        >
          Load in Workbench
          <ArrowUpRight className="w-3 h-3" />
        </button>
      </div>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger className="h-9 text-xs bg-secondary border-border">
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="bg-popover border-border max-h-80">
          <SelectGroup>
            <SelectLabel className="text-[11px] text-muted-foreground font-semibold">
              Active Workbench
            </SelectLabel>
            <SelectItem value={ACTIVE_SENTINEL} className="text-xs">
              Current Workbench ({activeArch.name})
            </SelectItem>
          </SelectGroup>

          {groupedPresets.map(([group, items]) => (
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

          {savedLibrary.length > 0 && (
            <SelectGroup>
              <SelectLabel className="text-[11px] text-muted-foreground font-semibold">
                Saved Custom Library
              </SelectLabel>
              {savedLibrary.map((rec) => (
                <SelectItem key={rec.id} value={`saved:${rec.id}`} className="text-xs">
                  {rec.arch.name} (saved)
                </SelectItem>
              ))}
            </SelectGroup>
          )}
        </SelectContent>
      </Select>
    </div>
  );

  const q4Row = report.memoryDiffs.find((m) => m.quantization === 'Q4_K_M') || report.memoryDiffs[0];

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            Architecture Diff Comparison
          </h1>
          <p className="text-xs text-muted-foreground mt-0.5">
            Side-by-side inspection of parameter deltas, layer rule changes, KV-cache &amp; GGUF memory footprints between any two presets or custom models.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setSelectionA(ACTIVE_SENTINEL);
              setSelectionB('m5-hydra-24b-a3b');
            }}
            className="h-8 text-xs whitespace-nowrap"
          >
            Compare Active vs Hydra-24B
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setSelectionA('qwen2.5-7b-target');
              setSelectionB('m5-kronos-14b-loop');
            }}
            className="h-8 text-xs whitespace-nowrap"
          >
            Qwen 2.5 vs Kronos-14B
          </Button>
        </div>
      </div>

      {/* Preset A vs Preset B Selector Bar */}
      <div className="border border-border rounded-lg bg-card p-4 flex flex-wrap items-end gap-3">
        {renderPresetSelect(selectionA, setSelectionA, 'Baseline (Architecture A)', archA)}

        <Button
          variant="outline"
          size="sm"
          onClick={handleSwap}
          className="h-9 px-3 text-xs shrink-0"
          title="Swap A and B"
        >
          <ArrowLeftRight className="w-3.5 h-3.5 mr-1.5" />
          Swap
        </Button>

        {renderPresetSelect(selectionB, setSelectionB, 'Candidate (Architecture B)', archB)}
      </div>

      {/* Delta Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="border border-border rounded-lg bg-card p-4 space-y-1">
          <div className="text-[11px] text-muted-foreground">Total Parameters Δ</div>
          <div className="text-base font-bold tabular-num text-foreground">
            {formatSignedParams(report.paramDelta)}
          </div>
          <div className="text-[11px] tabular-num text-muted-foreground">
            {formatParams(report.auditA.paramCount)} → {formatParams(report.auditB.paramCount)} (
            <span className={report.paramDelta > 0 ? 'text-amber-400' : 'text-emerald-400'}>
              {formatSignedPct(report.paramDeltaPct)}
            </span>
            )
          </div>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 space-y-1">
          <div className="text-[11px] text-muted-foreground">Active / Token Δ</div>
          <div className="text-base font-bold tabular-num text-primary">
            {formatSignedParams(report.activeParamDelta)}
          </div>
          <div className="text-[11px] tabular-num text-muted-foreground">
            {formatParams(report.auditA.activeParamCount)} → {formatParams(report.auditB.activeParamCount)} (
            <span className={report.activeParamDelta <= 0 ? 'text-emerald-400' : 'text-amber-400'}>
              {formatSignedPct(report.activeParamDeltaPct)}
            </span>
            )
          </div>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 space-y-1">
          <div className="text-[11px] text-muted-foreground">Q4_K_M Footprint Δ</div>
          <div className="text-base font-bold tabular-num text-foreground">
            {formatSignedBytes(q4Row.weightsDelta)}
          </div>
          <div className="text-[11px] tabular-num text-muted-foreground">
            {formatBytes(q4Row.weightsA)} → {formatBytes(q4Row.weightsB)}
          </div>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 space-y-1">
          <div className="text-[11px] text-muted-foreground">32 GB M5 QLoRA Peak</div>
          <div className="text-base font-bold tabular-num text-foreground">
            {report.m5TrainingQlora4PeakA.toFixed(1)} → {report.m5TrainingQlora4PeakB.toFixed(1)} GB
          </div>
          <div className="text-[11px] tabular-num text-muted-foreground">
            Δ {(report.m5TrainingQlora4PeakB - report.m5TrainingQlora4PeakA) >= 0 ? '+' : '−'}
            {Math.abs(report.m5TrainingQlora4PeakB - report.m5TrainingQlora4PeakA).toFixed(2)} GB (4-bit ckpt)
          </div>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 space-y-1">
          <div className="text-[11px] text-muted-foreground">Layer Rule Changes</div>
          <div className="text-base font-bold tabular-num flex items-center gap-2">
            <span className="text-emerald-400">+{report.layerSummary.added}</span>
            <span className="text-red-400">−{report.layerSummary.removed}</span>
            <span className="text-amber-400">~{report.layerSummary.modified}</span>
          </div>
          <div className="text-[11px] tabular-num text-muted-foreground">
            {report.layerSummary.unchanged} unchanged · {report.auditA.tensorCount} → {report.auditB.tensorCount} tensors
          </div>
        </div>
      </div>

      {/* Section 1: Parameter Breakdown Delta */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
          <span className="text-xs font-semibold text-foreground">
            Parameter Count Breakdown Delta
          </span>
          <span className="text-xs text-muted-foreground font-mono">
            {archA.name} vs {archB.name}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4">Component</th>
                <th className="text-right font-medium py-2.5 px-4">A: {archA.name}</th>
                <th className="text-right font-medium py-2.5 px-4">B: {archB.name}</th>
                <th className="text-right font-medium py-2.5 px-4">Delta (B − A)</th>
                <th className="text-right font-medium py-2.5 px-4">% Change</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {report.breakdownDiff.map((row) => (
                <tr key={row.category} className="hover:bg-secondary/30">
                  <td className="py-2.5 px-4 font-medium text-foreground">{row.category}</td>
                  <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                    {formatParams(row.a)}
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num text-foreground">
                    {formatParams(row.b)}
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right tabular-num font-medium ${
                      row.delta === 0
                        ? 'text-muted-foreground'
                        : row.delta > 0
                          ? 'text-amber-400'
                          : 'text-emerald-400'
                    }`}
                  >
                    {formatSignedParams(row.delta)}
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                    {formatSignedPct(row.deltaPct)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 2: Memory Footprint & M5 Throughput Delta */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-foreground">
            Memory Footprint &amp; 32K KV Cache Delta (Apple M5 Pro 48GB Reference)
          </span>
          <span className="text-xs text-muted-foreground">
            Includes Weights, KV/DeltaNet/MLA State Cache, Activations &amp; MTP Speedup
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4">Format</th>
                <th className="text-right font-medium py-2.5 px-4">Weights (A → B)</th>
                <th className="text-right font-medium py-2.5 px-4">32K KV Cache (A → B)</th>
                <th className="text-right font-medium py-2.5 px-4">Total RAM Δ</th>
                <th className="text-right font-medium py-2.5 px-4">M5 Pro Speed (A → B)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {report.memoryDiffs.map((row) => (
                <tr key={row.quantization} className="hover:bg-secondary/30">
                  <td className="py-2.5 px-4 font-mono font-semibold text-foreground">
                    {row.quantization}
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num">
                    <span className="text-muted-foreground">{formatBytes(row.weightsA)}</span>
                    <span className="mx-1.5 text-muted-foreground">→</span>
                    <span className="text-foreground font-medium">{formatBytes(row.weightsB)}</span>
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num">
                    <span className="text-muted-foreground">{formatBytes(row.kv32kA)}</span>
                    <span className="mx-1.5 text-muted-foreground">→</span>
                    <span
                      className={
                        row.kv32kDelta < 0
                          ? 'text-emerald-400 font-medium'
                          : row.kv32kDelta > 0
                            ? 'text-amber-400 font-medium'
                            : 'text-foreground'
                      }
                    >
                      {formatBytes(row.kv32kB)}
                    </span>
                  </td>
                  <td
                    className={`py-2.5 px-4 text-right tabular-num font-semibold ${
                      row.totalDelta < 0
                        ? 'text-emerald-400'
                        : row.totalDelta > 0
                          ? 'text-amber-400'
                          : 'text-muted-foreground'
                    }`}
                  >
                    {formatSignedBytes(row.totalDelta)}
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num">
                    <span className="text-muted-foreground">
                      ~{row.m5TokPerSecA >= 100 ? Math.round(row.m5TokPerSecA) : row.m5TokPerSecA.toFixed(1)}
                    </span>
                    <span className="mx-1.5 text-muted-foreground">→</span>
                    <span
                      className={
                        row.m5TokPerSecB >= row.m5TokPerSecA
                          ? 'text-emerald-400 font-semibold'
                          : 'text-amber-400 font-semibold'
                      }
                    >
                      ~{row.m5TokPerSecB >= 100 ? Math.round(row.m5TokPerSecB) : row.m5TokPerSecB.toFixed(1)} tok/s
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 3: Layer Rule Changes Diff */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="text-xs font-semibold text-foreground">
              Layer Rule Changes ({report.layerDiffs.length} canonical rules)
            </span>
            <span className="text-xs text-muted-foreground ml-2">
              +{report.layerSummary.added} added · −{report.layerSummary.removed} removed · ~{report.layerSummary.modified} modified
            </span>
          </div>
          <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer">
            <Switch checked={changedLayersOnly} onCheckedChange={setChangedLayersOnly} />
            <span>Show changed rules only</span>
          </label>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4 w-24">Status</th>
                <th className="text-left font-medium py-2.5 px-4">Canonical Layer Rule</th>
                <th className="text-left font-medium py-2.5 px-4">Baseline (A) Shape &amp; Metadata</th>
                <th className="text-left font-medium py-2.5 px-4">Candidate (B) Shape &amp; Metadata</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {visibleLayers.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-8 text-center text-muted-foreground">
                    All layer rules are identical between {archA.name} and {archB.name}.
                  </td>
                </tr>
              ) : (
                visibleLayers.map((entry) => {
                  const meta = statusMeta(entry.status);
                  const Icon = meta.Icon;
                  return (
                    <tr key={entry.name} className={meta.rowCls}>
                      <td className={`py-2.5 px-4 font-medium whitespace-nowrap ${meta.cls}`}>
                        <span className="inline-flex items-center gap-1">
                          <Icon className="w-3 h-3" />
                          {meta.label}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 font-mono text-foreground break-all">
                        <div>{entry.name}</div>
                        {entry.status === 'modified' && (
                          <div className="text-[10px] font-sans text-amber-400 mt-0.5">
                            Changed: {entry.changedFields.join(', ')}
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[11px] text-muted-foreground">
                        {entry.layerA ? (
                          <div>
                            <div className="text-foreground/85 tabular-num">
                              [{entry.resolvedShapeA?.join(' × ')}]
                            </div>
                            <div>
                              {entry.layerA.type} · {entry.layerA.repeat || 'once'}
                              {entry.layerA.activation && entry.layerA.activation !== 'none'
                                ? ` · ${entry.layerA.activation}`
                                : ''}
                            </div>
                          </div>
                        ) : (
                          <span>—</span>
                        )}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[11px] text-muted-foreground">
                        {entry.layerB ? (
                          <div>
                            <div className="text-foreground tabular-num">
                              [{entry.resolvedShapeB?.join(' × ')}]
                            </div>
                            <div>
                              {entry.layerB.type} · {entry.layerB.repeat || 'once'}
                              {entry.layerB.activation && entry.layerB.activation !== 'none'
                                ? ` · ${entry.layerB.activation}`
                                : ''}
                            </div>
                          </div>
                        ) : (
                          <span>—</span>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 4: Hyperparameter Spec Diff */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs font-semibold text-foreground">
            Architectural Hyperparameter Diff
          </span>
          <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer">
            <Switch checked={changedSpecsOnly} onCheckedChange={setChangedSpecsOnly} />
            <span>Changed parameters only</span>
          </label>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4">Specification</th>
                <th className="text-right font-medium py-2.5 px-4">A: {archA.name}</th>
                <th className="text-right font-medium py-2.5 px-4">B: {archB.name}</th>
                <th className="text-right font-medium py-2.5 px-4">Delta</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {visibleSpecs.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-8 text-center text-muted-foreground">
                    No hyperparameter differences detected.
                  </td>
                </tr>
              ) : (
                visibleSpecs.map((spec) => (
                  <tr key={spec.key} className={spec.changed ? 'bg-primary/5' : ''}>
                    <td className="py-2.5 px-4 text-foreground font-medium">{spec.label}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-num text-muted-foreground">
                      {spec.valueA}
                    </td>
                    <td
                      className={`py-2.5 px-4 text-right font-mono tabular-num ${
                        spec.changed ? 'text-primary font-semibold' : 'text-foreground'
                      }`}
                    >
                      {spec.valueB}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-num text-muted-foreground">
                      {spec.numericDelta !== undefined && spec.numericDelta !== 0
                        ? `${spec.numericDelta > 0 ? '+' : ''}${spec.numericDelta.toLocaleString()}`
                        : spec.changed
                          ? 'Changed'
                          : '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
