import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BookOpen, Check, Code2, Layers, ShieldCheck, SlidersHorizontal } from 'lucide-react';
import {
  BASE_MODELS,
  MODE_PROFILES,
  PROGRAMMING_LANGUAGES,
  estimateVocabPruning,
  getSystemTemplate,
} from '@/lib/workbench/catalog';
import {
  BaseModelSpec,
  ProgrammingLanguage,
  PruneEstimation,
  SpecializationMode,
  VocabScriptFilter,
} from '@/lib/workbench/types';

interface SpecializationStudioProps {
  mode: SpecializationMode;
  onModeChange: (mode: SpecializationMode) => void;
  selectedLanguages: ProgrammingLanguage[];
  onToggleLanguage: (lang: ProgrammingLanguage) => void;
  hybridCodeWeight: number;
  onHybridCodeWeightChange: (weight: number) => void;
  baseModel: BaseModelSpec;
  onBaseModelChange: (id: string) => void;
  scriptFilters: VocabScriptFilter;
  estimation: PruneEstimation;
  onGoToTab: (tab: 'pruner' | 'synthesizer' | 'training') => void;
}

const MODE_ORDER: SpecializationMode[] = ['english', 'code', 'hybrid'];

export const SpecializationStudio: React.FC<SpecializationStudioProps> = ({
  mode,
  onModeChange,
  selectedLanguages,
  onToggleLanguage,
  hybridCodeWeight,
  onHybridCodeWeightChange,
  baseModel,
  onBaseModelChange,
  scriptFilters,
  estimation,
  onGoToTab,
}) => {
  const activeProfile = MODE_PROFILES[mode];
  const systemTemplate = getSystemTemplate(mode, selectedLanguages);

  const retainedEnglishAndControl =
    baseModel.tokenBreakdown.english + baseModel.tokenBreakdown.specialAndByte;
  const retainedCode = baseModel.tokenBreakdown.code;
  const multilingualWaste =
    baseModel.tokenBreakdown.cjk +
    baseModel.tokenBreakdown.cyrillic +
    baseModel.tokenBreakdown.arabic +
    baseModel.tokenBreakdown.devanagari +
    baseModel.tokenBreakdown.sea +
    baseModel.tokenBreakdown.other;
  const remainingNonEnglish = Math.max(0, multilingualWaste - estimation.removedTokens);

  const vocabComparisonData = [
    {
      name: 'Baseline Model',
      'English & Control': Math.round(retainedEnglishAndControl / 1000),
      'Code Syntax': Math.round(retainedCode / 1000),
      'Multilingual Overhead': Math.round(multilingualWaste / 1000),
    },
    {
      name: 'Pruned Specialist',
      'English & Control': Math.round(retainedEnglishAndControl / 1000),
      'Code Syntax': Math.round(retainedCode / 1000),
      'Multilingual Overhead': Math.round(remainingNonEnglish / 1000),
    },
  ];

  const modelEfficiencyComparison = BASE_MODELS.slice(0, 5).map((m) => {
    const est = estimateVocabPruning(m, scriptFilters);
    return {
      model: m.name.replace('-Instruct', '').replace('-IT', '').replace('DeepSeek-R1-Distill-', 'DS-R1-'),
      vramFreed: Number(est.totalTrainingVramFreedGb.toFixed(2)),
      prunedPct: Number(est.removedPct.toFixed(1)),
      isSelected: m.id === baseModel.id,
    };
  });

  const getModeIcon = (m: SpecializationMode) => {
    if (m === 'english') return <BookOpen className="w-4 h-4" />;
    if (m === 'code') return <Code2 className="w-4 h-4" />;
    return <Layers className="w-4 h-4" />;
  };

  return (
    <div className="space-y-6">
      {/* Header Row */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-wider text-blue-400 mb-1">
            Core Architecture · Domain-Locked Pipeline
          </p>
          <h1 className="text-xl font-semibold text-foreground tracking-tight">
            Specialization Mode & Allocation Profile
          </h1>
          <p className="text-xs text-muted-foreground mt-1 max-w-2xl">
            Eliminate multilingual tokenizer bloat and dedicate 100% of dataset tokens, embedding rows, and adapter rank strictly to English and Code.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <label htmlFor="spec-base-model" className="text-xs text-muted-foreground">
            Base Model
          </label>
          <select
            id="spec-base-model"
            value={baseModel.id}
            onChange={(e) => onBaseModelChange(e.target.value)}
            className="bg-input border border-border rounded-md px-2.5 py-1.5 text-xs font-mono text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
          >
            {BASE_MODELS.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} ({(m.vocabSize / 1000).toFixed(0)}K vocab)
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Mode A / Mode B / Mode C Mutually Exclusive Profile Selector */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
            1. Select Mutually Exclusive Specialization Profile
          </h2>
          <span className="text-[11px] font-mono text-muted-foreground">
            Active: <span className="text-foreground">{activeProfile.code}</span>
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {MODE_ORDER.map((m) => {
            const profile = MODE_PROFILES[m];
            const isSelected = mode === m;
            return (
              <button
                key={m}
                type="button"
                onClick={() => onModeChange(m)}
                className={`text-left rounded-lg border p-4 transition-colors cursor-pointer flex flex-col justify-between ${
                  isSelected
                    ? 'bg-[#141C2B] border-primary ring-1 ring-primary/40'
                    : 'bg-card border-border hover:border-[#34435E] hover:bg-[#131926]'
                }`}
              >
                <div>
                  <div className="flex items-center justify-between mb-2.5">
                    <div className="flex items-center gap-2">
                      <span
                        className={`p-1.5 rounded-md border ${
                          isSelected
                            ? 'bg-primary/15 border-primary/40 text-blue-400'
                            : 'bg-secondary border-border text-muted-foreground'
                        }`}
                      >
                        {getModeIcon(m)}
                      </span>
                      <span className="text-[11px] font-mono font-semibold text-blue-400">
                        {profile.code}
                      </span>
                    </div>
                    <span
                      className={`w-4 h-4 rounded-full border flex items-center justify-center ${
                        isSelected
                          ? 'bg-primary border-primary text-white'
                          : 'border-muted-foreground/40'
                      }`}
                    >
                      {isSelected && <Check className="w-2.5 h-2.5 stroke-[3]" />}
                    </span>
                  </div>

                  <h3 className="text-sm font-semibold text-foreground leading-snug">
                    {profile.title}
                  </h3>
                  <p className="text-xs text-muted-foreground mt-1.5 leading-relaxed">
                    {profile.subtitle}
                  </p>

                  <ul className="mt-3 pt-3 border-t border-border/70 space-y-1.5">
                    {profile.rules.map((rule) => (
                      <li key={rule} className="text-[11px] text-foreground/85 flex items-start gap-2">
                        <span className="text-emerald-400 mt-0.5 shrink-0">›</span>
                        <span>{rule}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="mt-4 pt-2.5 border-t border-border/60 flex items-center justify-between text-[11px] font-mono text-muted-foreground">
                  <span className="truncate">{profile.datasetMix}</span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Mode-Specific Configuration & System Prompt Template */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Mode Controls */}
        <div className="lg:col-span-7 bg-card border border-border rounded-lg p-5 space-y-5">
          <div className="flex items-center justify-between border-b border-border pb-3">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-blue-400" />
              <h2 className="text-sm font-semibold text-foreground">
                {mode === 'english'
                  ? 'Mode A Strict English Guardrails'
                  : mode === 'code'
                    ? 'Mode B Target Programming Languages'
                    : 'Mode C Hybrid Weighting & Language Targets'}
              </h2>
            </div>
            <span className="text-[11px] font-mono text-emerald-400">100% English Prose Locked</span>
          </div>

          {mode === 'english' && (
            <div className="space-y-3 text-xs">
              <p className="text-muted-foreground leading-relaxed">
                Mode A configures the synthesis pipeline, Strict-English gatekeeper, and evaluation rubric exclusively for natural English conversation, creative fiction, subtext-rich dialogue, and stylistic rewrites.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                {[
                  {
                    label: 'Non-English Rejection',
                    value: 'Blocks CJK, Cyrillic, Arabic, Indic & foreign diacritic phrases',
                  },
                  {
                    label: 'No Translation Pairs',
                    value: 'Automatically rejects bilingual translation and code-switching prompts',
                  },
                  {
                    label: 'Prose Purity',
                    value: 'Flags fenced code blocks so embedding capacity focuses on narrative tone',
                  },
                  {
                    label: 'Synthetic Mix',
                    value: 'Multi-turn dialogue, fiction scenes, character voice & editorial rewrites',
                  },
                ].map((item) => (
                  <div
                    key={item.label}
                    className="bg-secondary/60 border border-border rounded-md p-3"
                  >
                    <div className="text-[11px] font-mono font-medium text-foreground">
                      {item.label}
                    </div>
                    <div className="text-[11px] text-muted-foreground mt-1 leading-relaxed">
                      {item.value}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(mode === 'code' || mode === 'hybrid') && (
            <div className="space-y-4">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-medium text-foreground">
                    Target Programming Languages
                  </span>
                  <span className="text-[11px] font-mono text-muted-foreground tabular-num">
                    {selectedLanguages.length} / {PROGRAMMING_LANGUAGES.length} selected
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
                  {PROGRAMMING_LANGUAGES.map((lang) => {
                    const checked = selectedLanguages.includes(lang);
                    return (
                      <label
                        key={lang}
                        className={`flex items-center gap-2 px-3 py-2 rounded-md border text-xs cursor-pointer transition-colors select-none ${
                          checked
                            ? 'bg-primary/12 border-primary/60 text-foreground'
                            : 'bg-secondary/40 border-border text-muted-foreground hover:border-[#34435E]'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => onToggleLanguage(lang)}
                          className="accent-blue-500 rounded cursor-pointer"
                        />
                        <span className="font-mono text-[11px] truncate">{lang}</span>
                      </label>
                    );
                  })}
                </div>
              </div>

              {mode === 'hybrid' && (
                <div className="pt-3 border-t border-border space-y-3">
                  <div className="flex items-center justify-between">
                    <label
                      htmlFor="hybrid-weight-slider"
                      className="text-xs font-medium text-foreground"
                    >
                      Hybrid Dataset Weighting (Code vs. English Creative & Conversation)
                    </label>
                    <span className="text-xs font-mono tabular-num text-blue-400">
                      {hybridCodeWeight}% Code / {100 - hybridCodeWeight}% English
                    </span>
                  </div>

                  <input
                    id="hybrid-weight-slider"
                    type="range"
                    min={10}
                    max={90}
                    step={5}
                    value={hybridCodeWeight}
                    onChange={(e) => onHybridCodeWeightChange(Number(e.target.value))}
                    className="w-full accent-blue-500 cursor-pointer"
                  />

                  <div className="h-2.5 w-full rounded-sm overflow-hidden flex bg-secondary border border-border">
                    <div
                      className="bg-blue-500 transition-all"
                      style={{ width: `${hybridCodeWeight}%` }}
                    />
                    <div
                      className="bg-emerald-500 transition-all"
                      style={{ width: `${100 - hybridCodeWeight}%` }}
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground pt-1">
                    <span>
                      Task Tagging: <code className="text-blue-400">[MODE:CODE]</code> ({hybridCodeWeight}%) ·{' '}
                      <code className="text-emerald-400">[MODE:ENGLISH]</code> ({100 - hybridCodeWeight}%)
                    </span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: System Prompt Template Preview & Quick Flow */}
        <div className="lg:col-span-5 bg-card border border-border rounded-lg p-5 flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between border-b border-border pb-3">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-foreground">
                  Active System Template
                </h2>
              </div>
              <span className="text-[11px] font-mono text-muted-foreground">train.jsonl</span>
            </div>

            <pre className="bg-[#0B0E14] border border-border rounded-md p-3.5 text-[11px] font-mono text-foreground/90 whitespace-pre-wrap leading-relaxed">
              {systemTemplate}
            </pre>

            {mode === 'hybrid' && (
              <div className="text-[11px] font-mono text-muted-foreground space-y-1 bg-secondary/40 border border-border rounded-md p-3">
                <div className="text-foreground/80 font-medium mb-1">Explicit Mode Prompt Tags</div>
                <div>
                  <span className="text-blue-400">[MODE:CODE]</span> Write a lock-free ring buffer in Rust...
                </div>
                <div>
                  <span className="text-emerald-400">[MODE:ENGLISH]</span> Draft an atmospheric dialogue scene...
                </div>
              </div>
            )}
          </div>

          <div className="pt-3 border-t border-border flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onGoToTab('pruner')}
              className="px-3 py-1.5 text-xs font-medium rounded-md bg-secondary hover:bg-accent text-foreground border border-border transition-colors cursor-pointer"
            >
              Configure Vocab Pruner →
            </button>
            <button
              type="button"
              onClick={() => onGoToTab('synthesizer')}
              className="px-3 py-1.5 text-xs font-medium rounded-md bg-primary hover:bg-blue-600 text-white transition-colors cursor-pointer"
            >
              Synthesize {activeProfile.code} Data →
            </button>
          </div>
        </div>
      </div>

      {/* Interactive Recharts Visualizations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Chart 1: Baseline Multilingual Waste vs Pruned Allocation */}
        <div className="bg-card border border-border rounded-lg p-5">
          <div className="flex items-start justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-foreground">
                Multilingual Token Waste vs. Pruned Allocation
              </h3>
              <p className="text-[11px] text-muted-foreground mt-0.5">
                {baseModel.name} vocabulary (thousands of tokens) before & after pruning
              </p>
            </div>
            <span className="text-xs font-mono tabular-num text-emerald-400">
              -{estimation.removedPct.toFixed(1)}% vocab
            </span>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={vocabComparisonData}
                margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1E2738" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#8B98AD', fontSize: 11 }}
                  axisLine={{ stroke: '#232D3F' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#8B98AD', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  unit="K"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#111620',
                    borderColor: '#232D3F',
                    borderRadius: 6,
                    fontSize: 12,
                    color: '#E6ECF5',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11, color: '#8B98AD' }} />
                <Bar dataKey="English & Control" stackId="a" fill="#10B981" radius={[0, 0, 0, 0]} />
                <Bar dataKey="Code Syntax" stackId="a" fill="#3B82F6" radius={[0, 0, 0, 0]} />
                <Bar
                  dataKey="Multilingual Overhead"
                  stackId="a"
                  fill="#F59E0B"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Reallocatable Training VRAM Across Open-Weight Base Models */}
        <div className="bg-card border border-border rounded-lg p-5">
          <div className="flex items-start justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-foreground">
                Freed Training VRAM by Base Model (GB)
              </h3>
              <p className="text-[11px] text-muted-foreground mt-0.5">
                Combined BF16 embedding weights + cross-entropy logits buffer recovered
              </p>
            </div>
            <span className="text-xs font-mono tabular-num text-blue-400">
              +{estimation.totalTrainingVramFreedGb.toFixed(2)} GB active
            </span>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={modelEfficiencyComparison}
                margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1E2738" vertical={false} />
                <XAxis
                  dataKey="model"
                  tick={{ fill: '#8B98AD', fontSize: 10 }}
                  axisLine={{ stroke: '#232D3F' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#8B98AD', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  unit=" GB"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#111620',
                    borderColor: '#232D3F',
                    borderRadius: 6,
                    fontSize: 12,
                    color: '#E6ECF5',
                  }}
                  formatter={(value: number) => [`${value.toFixed(2)} GB freed`, 'Training VRAM']}
                />
                <Bar dataKey="vramFreed" radius={[4, 4, 0, 0]}>
                  {modelEfficiencyComparison.map((entry) => (
                    <Cell
                      key={entry.model}
                      fill={entry.isSelected ? '#3B82F6' : '#2B3A55'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
