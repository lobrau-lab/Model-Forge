import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowUpRight, Check, Copy, Download, Lock, Scissors, Sparkles } from 'lucide-react';
import {
  BASE_MODELS,
  PRESERVATION_WHITELIST,
  SCRIPT_FAMILIES,
} from '@/lib/workbench/catalog';
import { generatePruneVocabPy } from '@/lib/workbench/generators';
import {
  BaseModelSpec,
  PruneEstimation,
  ScriptFamilyKey,
  SpecializationMode,
  VocabScriptFilter,
} from '@/lib/workbench/types';

interface VocabPrunerViewProps {
  mode: SpecializationMode;
  baseModel: BaseModelSpec;
  onBaseModelChange: (id: string) => void;
  scriptFilters: VocabScriptFilter;
  onToggleScriptFilter: (key: ScriptFamilyKey) => void;
  onSetAllFilters: (pruneAll: boolean) => void;
  estimation: PruneEstimation;
  onApplyReallocation: (rank: number, alpha: number, maxSeqLen: number) => void;
}

export const VocabPrunerView: React.FC<VocabPrunerViewProps> = ({
  mode,
  baseModel,
  onBaseModelChange,
  scriptFilters,
  onToggleScriptFilter,
  onSetAllFilters,
  estimation,
  onApplyReallocation,
}) => {
  const [copied, setCopied] = useState(false);
  const [applied, setApplied] = useState(false);

  const pruneScript = useMemo(
    () => generatePruneVocabPy(baseModel, scriptFilters, mode),
    [baseModel, scriptFilters, mode]
  );

  const breakdownChartData = useMemo(() => {
    const b = baseModel.tokenBreakdown;
    return [
      { name: 'English Core', tokens: b.english, status: 'retained', color: '#10B981' },
      { name: 'Code & Ops', tokens: b.code, status: 'retained', color: '#3B82F6' },
      { name: 'Bytes & Special', tokens: b.specialAndByte, status: 'retained', color: '#6366F1' },
      {
        name: 'CJK / Hangul',
        tokens: b.cjk,
        status: scriptFilters.cjk ? 'pruned' : 'retained',
        color: scriptFilters.cjk ? '#F59E0B' : '#475569',
      },
      {
        name: 'Cyrillic',
        tokens: b.cyrillic,
        status: scriptFilters.cyrillic ? 'pruned' : 'retained',
        color: scriptFilters.cyrillic ? '#F59E0B' : '#475569',
      },
      {
        name: 'Arabic / Farsi',
        tokens: b.arabic,
        status: scriptFilters.arabic ? 'pruned' : 'retained',
        color: scriptFilters.arabic ? '#F59E0B' : '#475569',
      },
      {
        name: 'Devanagari',
        tokens: b.devanagari,
        status: scriptFilters.devanagari ? 'pruned' : 'retained',
        color: scriptFilters.devanagari ? '#F59E0B' : '#475569',
      },
      {
        name: 'SE Asian',
        tokens: b.sea,
        status: scriptFilters.sea ? 'pruned' : 'retained',
        color: scriptFilters.sea ? '#F59E0B' : '#475569',
      },
      {
        name: 'Other Scripts',
        tokens: b.other,
        status: scriptFilters.other ? 'pruned' : 'retained',
        color: scriptFilters.other ? '#F59E0B' : '#475569',
      },
    ];
  }, [baseModel, scriptFilters]);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(pruneScript);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadPy = () => {
    const blob = new Blob([pruneScript], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'prune_vocab.py';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleApply = () => {
    onApplyReallocation(
      estimation.recommendedLoraRank,
      estimation.recommendedLoraAlpha,
      estimation.recommendedMaxSeqLen
    );
    setApplied(true);
    setTimeout(() => setApplied(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-wider text-blue-400 mb-1">
            Tokenizer & Embedding Surgery · Safetensors
          </p>
          <h1 className="text-xl font-semibold text-foreground tracking-tight">
            Vocabulary & Tokenizer Pruning Engine
          </h1>
          <p className="text-xs text-muted-foreground mt-1 max-w-2xl">
            Strip unused non-English rows from <code className="text-foreground">tokenizer.json</code>,{' '}
            <code className="text-foreground">embed_tokens</code>, and{' '}
            <code className="text-foreground">lm_head</code> while protecting byte fallbacks and code syntax.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <label htmlFor="pruner-model-select" className="text-xs text-muted-foreground">
            Target Checkpoint
          </label>
          <select
            id="pruner-model-select"
            value={baseModel.id}
            onChange={(e) => onBaseModelChange(e.target.value)}
            className="bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
          >
            {BASE_MODELS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* KPI Metric Row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-card border border-border rounded-lg p-4">
          <div className="text-[11px] text-muted-foreground">Pruned Vocabulary</div>
          <div className="text-xl font-semibold tabular-num text-foreground mt-1">
            {estimation.prunedVocab.toLocaleString()}
          </div>
          <div className="text-[11px] font-mono text-emerald-400 mt-1 tabular-num">
            -{estimation.removedTokens.toLocaleString()} tokens (-{estimation.removedPct.toFixed(1)}%)
          </div>
        </div>

        <div className="bg-card border border-border rounded-lg p-4">
          <div className="text-[11px] text-muted-foreground">Embedding Params Removed</div>
          <div className="text-xl font-semibold tabular-num text-foreground mt-1">
            {estimation.paramsRemovedMillions.toFixed(1)}M
          </div>
          <div className="text-[11px] font-mono text-muted-foreground mt-1">
            d={baseModel.hiddenSize} × {estimation.matricesCount} {baseModel.tiedEmbeddings ? '(tied)' : '(embed+lm_head)'}
          </div>
        </div>

        <div className="bg-card border border-border rounded-lg p-4">
          <div className="text-[11px] text-muted-foreground">Reallocatable Training VRAM</div>
          <div className="text-xl font-semibold tabular-num text-emerald-400 mt-1">
            +{estimation.totalTrainingVramFreedGb.toFixed(2)} GB
          </div>
          <div className="text-[11px] font-mono text-muted-foreground mt-1 tabular-num">
            {estimation.freedWeightsBf16Gb.toFixed(2)} GB wt + {estimation.freedLogitsBufferGb.toFixed(2)} GB logits
          </div>
        </div>

        <div className="bg-card border border-border rounded-lg p-4">
          <div className="text-[11px] text-muted-foreground">Recommended Reinvestment</div>
          <div className="text-xl font-semibold tabular-num text-blue-400 mt-1">
            r={estimation.recommendedLoraRank} · {(estimation.recommendedMaxSeqLen / 1024).toFixed(0)}K ctx
          </div>
          <div className="text-[11px] font-mono text-muted-foreground mt-1 tabular-num">
            alpha={estimation.recommendedLoraAlpha} (up from r={estimation.baselineLoraRank})
          </div>
        </div>
      </div>

      {/* Main Two-Column Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Left Column: Script Filters, Whitelist, Reallocation Calculator */}
        <div className="xl:col-span-6 space-y-5">
          {/* Script & Token Filtering */}
          <div className="bg-card border border-border rounded-lg p-5">
            <div className="flex items-center justify-between border-b border-border pb-3 mb-4">
              <div className="flex items-center gap-2">
                <Scissors className="w-4 h-4 text-amber-400" />
                <h2 className="text-sm font-semibold text-foreground">
                  Script & Token Family Pruning
                </h2>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => onSetAllFilters(true)}
                  className="text-[11px] font-mono text-blue-400 hover:underline cursor-pointer"
                >
                  Prune All
                </button>
                <span className="text-border">|</span>
                <button
                  type="button"
                  onClick={() => onSetAllFilters(false)}
                  className="text-[11px] font-mono text-muted-foreground hover:text-foreground cursor-pointer"
                >
                  Keep All
                </button>
              </div>
            </div>

            <div className="space-y-2.5">
              {SCRIPT_FAMILIES.map((family) => {
                const isPruned = scriptFilters[family.key];
                const tokenCount = baseModel.tokenBreakdown[family.key];
                return (
                  <label
                    key={family.key}
                    className={`flex items-start justify-between gap-3 p-3 rounded-md border cursor-pointer transition-colors ${
                      isPruned
                        ? 'bg-[#181512] border-amber-500/35'
                        : 'bg-secondary/35 border-border hover:border-[#34435E]'
                    }`}
                  >
                    <div className="flex items-start gap-3">
                      <input
                        type="checkbox"
                        checked={isPruned}
                        onChange={() => onToggleScriptFilter(family.key)}
                        className="mt-0.5 accent-amber-500 cursor-pointer"
                      />
                      <div>
                        <div className="text-xs font-medium text-foreground">
                          {family.label}
                        </div>
                        <div className="text-[11px] font-mono text-muted-foreground mt-0.5">
                          {family.unicodeRanges}
                        </div>
                        <div className="text-[11px] text-muted-foreground/85 mt-0.5">
                          {family.description}
                        </div>
                      </div>
                    </div>
                    <div className="text-right shrink-0">
                      <div
                        className={`text-xs font-mono tabular-num font-medium ${
                          isPruned ? 'text-amber-400' : 'text-muted-foreground'
                        }`}
                      >
                        {isPruned ? '-' : ''}
                        {tokenCount.toLocaleString()}
                      </div>
                      <div className="text-[10px] font-mono text-muted-foreground">
                        {isPruned ? 'PRUNED' : 'KEPT'}
                      </div>
                    </div>
                  </label>
                );
              })}
            </div>
          </div>

          {/* Mandatory Preservation Whitelist */}
          <div className="bg-card border border-border rounded-lg p-5">
            <div className="flex items-center justify-between border-b border-border pb-3 mb-4">
              <div className="flex items-center gap-2">
                <Lock className="w-4 h-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-foreground">
                  Mandatory Preservation Whitelist
                </h2>
              </div>
              <span className="text-[11px] font-mono text-emerald-400">Always Protected</span>
            </div>

            <div className="divide-y divide-border/70">
              {PRESERVATION_WHITELIST.map((item) => (
                <div key={item.id} className="py-2.5 first:pt-0 last:pb-0 flex items-start justify-between gap-3">
                  <div>
                    <div className="text-xs font-medium text-foreground">{item.title}</div>
                    <div className="text-[11px] text-muted-foreground mt-0.5 leading-relaxed">
                      {item.detail}
                    </div>
                  </div>
                  <span className="text-[11px] font-mono text-emerald-400 shrink-0">
                    {item.countLabel}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Memory Reallocation Calculator */}
          <div className="bg-card border border-border rounded-lg p-5">
            <div className="flex items-center justify-between border-b border-border pb-3 mb-4">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-blue-400" />
                <h2 className="text-sm font-semibold text-foreground">
                  Memory Reallocation Calculator
                </h2>
              </div>
              <span className="text-[11px] font-mono text-muted-foreground">
                {baseModel.hfRepo}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-border text-[11px] text-muted-foreground text-left">
                    <th className="py-2 font-medium">Resource / Hyperparameter</th>
                    <th className="py-2 font-medium text-right">Baseline</th>
                    <th className="py-2 font-medium text-right">Reallocated</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/60 font-mono text-[11px] tabular-num">
                  <tr>
                    <td className="py-2 font-sans text-foreground">BF16 Checkpoint Footprint Saved</td>
                    <td className="py-2 text-right text-muted-foreground">0.00 GB</td>
                    <td className="py-2 text-right text-emerald-400">
                      -{estimation.freedWeightsBf16Gb.toFixed(2)} GB
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 font-sans text-foreground">4-Bit Quantized Footprint Saved</td>
                    <td className="py-2 text-right text-muted-foreground">0.00 GB</td>
                    <td className="py-2 text-right text-emerald-400">
                      -{estimation.freedWeights4BitGb.toFixed(2)} GB
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 font-sans text-foreground">Cross-Entropy Logits Buffer Freed</td>
                    <td className="py-2 text-right text-muted-foreground">Full V</td>
                    <td className="py-2 text-right text-emerald-400">
                      +{estimation.freedLogitsBufferGb.toFixed(2)} GB
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 font-sans text-foreground">Recommended LoRA Rank (r)</td>
                    <td className="py-2 text-right text-muted-foreground">
                      r={estimation.baselineLoraRank}
                    </td>
                    <td className="py-2 text-right text-blue-400 font-semibold">
                      r={estimation.recommendedLoraRank}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 font-sans text-foreground">Recommended lora_alpha</td>
                    <td className="py-2 text-right text-muted-foreground">
                      {estimation.baselineLoraRank * 2}
                    </td>
                    <td className="py-2 text-right text-blue-400 font-semibold">
                      {estimation.recommendedLoraAlpha}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 font-sans text-foreground">Recommended Max Context Length</td>
                    <td className="py-2 text-right text-muted-foreground">
                      {estimation.baselineMaxSeqLen.toLocaleString()}
                    </td>
                    <td className="py-2 text-right text-blue-400 font-semibold">
                      {estimation.recommendedMaxSeqLen.toLocaleString()}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <button
              type="button"
              onClick={handleApply}
              className="mt-4 w-full py-2 px-3 rounded-md bg-primary hover:bg-blue-600 text-white text-xs font-medium flex items-center justify-center gap-2 transition-colors cursor-pointer"
            >
              {applied ? (
                <>
                  <Check className="w-3.5 h-3.5" />
                  Applied r={estimation.recommendedLoraRank}, alpha={estimation.recommendedLoraAlpha}, seq={estimation.recommendedMaxSeqLen} to Training Config
                </>
              ) : (
                <>
                  <ArrowUpRight className="w-3.5 h-3.5" />
                  Apply Reallocated Rank & Context Budget to Training Config
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right Column: Token Breakdown Chart + Standalone prune_vocab.py Preview */}
        <div className="xl:col-span-6 space-y-5">
          <div className="bg-card border border-border rounded-lg p-5">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h2 className="text-sm font-semibold text-foreground">
                  Tokenizer Partition Breakdown
                </h2>
                <p className="text-[11px] text-muted-foreground mt-0.5">
                  Green/Blue = Retained · Amber = Stripped from embed_tokens & lm_head
                </p>
              </div>
              <span className="text-xs font-mono tabular-num text-muted-foreground">
                Total: {baseModel.vocabSize.toLocaleString()}
              </span>
            </div>

            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={breakdownChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 16, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E2738" horizontal={false} />
                  <XAxis
                    type="number"
                    tick={{ fill: '#8B98AD', fontSize: 10 }}
                    axisLine={{ stroke: '#232D3F' }}
                    tickFormatter={(v: number) => `${Math.round(v / 1000)}K`}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={92}
                    tick={{ fill: '#CBD5E1', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#111620',
                      borderColor: '#232D3F',
                      borderRadius: 6,
                      fontSize: 12,
                      color: '#E6ECF5',
                    }}
                    formatter={(val: number) => [`${val.toLocaleString()} tokens`, 'Count']}
                  />
                  <Bar dataKey="tokens" radius={[0, 4, 4, 0]}>
                    {breakdownChartData.map((item) => (
                      <Cell key={item.name} fill={item.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Standalone prune_vocab.py Script Viewer */}
          <div className="bg-card border border-border rounded-lg overflow-hidden flex flex-col">
            <div className="flex items-center justify-between px-4 py-3 border-b border-border bg-secondary/50">
              <div>
                <div className="text-xs font-mono font-semibold text-foreground">
                  prune_vocab.py
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Standalone Python · transformers + safetensors · 64-aligned vocab padding
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopy}
                  className="px-2.5 py-1.5 rounded-md bg-secondary hover:bg-accent border border-border text-xs text-foreground flex items-center gap-1.5 cursor-pointer transition-colors"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={handleDownloadPy}
                  className="px-2.5 py-1.5 rounded-md bg-primary hover:bg-blue-600 text-xs text-white flex items-center gap-1.5 cursor-pointer transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download .py
                </button>
              </div>
            </div>

            <pre className="p-4 bg-[#090C11] text-[11px] font-mono text-slate-300 overflow-x-auto max-h-[520px] custom-scrollbar leading-relaxed">
              {pruneScript}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
};
