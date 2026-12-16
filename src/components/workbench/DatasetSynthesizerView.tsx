import React, { useMemo, useState } from 'react';
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  FileJson,
  FlaskConical,
  Loader2,
  Plus,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
  XCircle,
} from 'lucide-react';
import { MODE_PROFILES, getSystemTemplate } from '@/lib/workbench/catalog';
import { formatBenchmarksToJsonl, formatSamplesToJsonl } from '@/lib/workbench/generators';
import {
  AuditedSample,
  BenchmarkPrompt,
  ProgrammingLanguage,
  SpecializationMode,
} from '@/lib/workbench/types';

interface DatasetSynthesizerViewProps {
  mode: SpecializationMode;
  selectedLanguages: ProgrammingLanguage[];
  hybridCodeWeight: number;
  samples: AuditedSample[];
  onAddSamples: (newSamples: AuditedSample[]) => void;
  onReplaceSamples: (updated: AuditedSample[]) => void;
  onDeleteSample: (id: string) => void;
  onToggleSplit: (id: string) => void;
  benchmarks: BenchmarkPrompt[];
  onReplaceBenchmarks: (updated: BenchmarkPrompt[]) => void;
}

type InspectorView = 'table' | 'train_jsonl' | 'eval_jsonl' | 'benchmarks';
type StatusFilter = 'all' | 'passed' | 'failed' | 'train' | 'eval';

export const DatasetSynthesizerView: React.FC<DatasetSynthesizerViewProps> = ({
  mode,
  selectedLanguages,
  hybridCodeWeight,
  samples,
  onAddSamples,
  onReplaceSamples,
  onDeleteSample,
  onToggleSplit,
  benchmarks,
  onReplaceBenchmarks,
}) => {
  const profile = MODE_PROFILES[mode];
  const [topic, setTopic] = useState(profile.defaultTopic);
  const [style, setStyle] = useState(profile.defaultStyle);
  const [sampleCount, setSampleCount] = useState(4);

  const [isSynthesizing, setIsSynthesizing] = useState(false);
  const [isAuditing, setIsAuditing] = useState(false);
  const [isGeneratingBench, setIsGeneratingBench] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const [inspectorView, setInspectorView] = useState<InspectorView>('table');
  const [filter, setFilter] = useState<StatusFilter>('all');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [copiedJsonl, setCopiedJsonl] = useState(false);

  // Manual Strict-English Gatekeeper test panel
  const [showManualAudit, setShowManualAudit] = useState(false);
  const [manualPrompt, setManualPrompt] = useState('');
  const [manualResponse, setManualResponse] = useState('');

  // Keep default topic synced when switching modes if user hasn't typed custom text
  React.useEffect(() => {
    setTopic(MODE_PROFILES[mode].defaultTopic);
    setStyle(MODE_PROFILES[mode].defaultStyle);
  }, [mode]);

  const filteredSamples = useMemo(() => {
    return samples.filter((s) => {
      if (filter === 'passed') return s.auditPassed;
      if (filter === 'failed') return !s.auditPassed;
      if (filter === 'train') return s.split === 'train';
      if (filter === 'eval') return s.split === 'eval';
      return true;
    });
  }, [samples, filter]);

  const stats = useMemo(() => {
    const passed = samples.filter((s) => s.auditPassed).length;
    const failed = samples.length - passed;
    const trainCount = samples.filter((s) => s.split === 'train' && s.auditPassed).length;
    const evalCount = samples.filter((s) => s.split === 'eval' && s.auditPassed).length;
    const totalTokens = samples.reduce((acc, s) => acc + s.tokenCount, 0);
    const avgCodeRatio =
      samples.length > 0
        ? Math.round(samples.reduce((acc, s) => acc + s.codeRatio, 0) / samples.length)
        : 0;
    return {
      passed,
      failed,
      trainCount,
      evalCount,
      totalTokens,
      avgCodeRatio,
      avgEnglishRatio: 100 - avgCodeRatio,
    };
  }, [samples]);

  const handleSynthesize = async () => {
    setErrorMsg(null);
    setStatusNotice(null);
    setIsSynthesizing(true);
    try {
      const resp = await fetch('/api/synthesize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          topic,
          style,
          sampleCount,
          languages: selectedLanguages,
          hybridCodeWeight,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Synthesis failed (${resp.status})`);
      }
      const generated: AuditedSample[] = Array.isArray(data.samples) ? data.samples : [];
      onAddSamples(generated);
      const passCount = generated.filter((s) => s.auditPassed).length;
      setStatusNotice(
        `Synthesized ${generated.length} ${profile.code} samples via Gemini (${passCount}/${generated.length} passed Strict-English Gatekeeper).`
      );
      setInspectorView('table');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to synthesize dataset samples.');
    } finally {
      setIsSynthesizing(false);
    }
  };

  const handleReAuditAll = async () => {
    if (samples.length === 0) return;
    setErrorMsg(null);
    setStatusNotice(null);
    setIsAuditing(true);
    try {
      const resp = await fetch('/api/audit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          samples: samples.map((s) => ({
            id: s.id,
            taskTag: s.taskTag,
            language: s.language,
            system: s.system,
            prompt: s.prompt,
            response: s.response,
            split: s.split,
          })),
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Audit failed (${resp.status})`);
      }
      onReplaceSamples(data.samples);
      setStatusNotice(`Re-audited ${data.samples.length} samples against ${profile.code} Strict-English rules.`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Audit request failed.');
    } finally {
      setIsAuditing(false);
    }
  };

  const handleManualAuditAdd = async () => {
    if (!manualPrompt.trim() || !manualResponse.trim()) return;
    setErrorMsg(null);
    setIsAuditing(true);
    try {
      const resp = await fetch('/api/audit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          samples: [
            {
              taskTag: 'manual_audit_entry',
              language: mode !== 'english' ? selectedLanguages[0] : undefined,
              system: getSystemTemplate(mode, selectedLanguages),
              prompt: manualPrompt,
              response: manualResponse,
              split: 'train',
            },
          ],
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Audit failed (${resp.status})`);
      }
      onAddSamples(data.samples);
      setManualPrompt('');
      setManualResponse('');
      setShowManualAudit(false);
      setStatusNotice('Manual sample audited by Strict-English Gatekeeper and added to inspector.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Manual audit failed.');
    } finally {
      setIsAuditing(false);
    }
  };

  const handleGenerateBenchmarks = async () => {
    setErrorMsg(null);
    setStatusNotice(null);
    setIsGeneratingBench(true);
    try {
      const resp = await fetch('/api/benchmarks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          topic,
          languages: selectedLanguages,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Benchmark generation failed (${resp.status})`);
      }
      onReplaceBenchmarks(data.benchmarks || []);
      setStatusNotice(`Generated ${(data.benchmarks || []).length} domain-locked evaluation prompts via Gemini.`);
      setInspectorView('benchmarks');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to generate evaluation benchmarks.');
    } finally {
      setIsGeneratingBench(false);
    }
  };

  const activeJsonlText = useMemo(() => {
    if (inspectorView === 'train_jsonl') return formatSamplesToJsonl(samples, 'train', true);
    if (inspectorView === 'eval_jsonl') return formatSamplesToJsonl(samples, 'eval', true);
    if (inspectorView === 'benchmarks') return formatBenchmarksToJsonl(benchmarks);
    return '';
  }, [inspectorView, samples, benchmarks]);

  const handleCopyJsonl = async () => {
    await navigator.clipboard.writeText(activeJsonlText);
    setCopiedJsonl(true);
    setTimeout(() => setCopiedJsonl(false), 1800);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-border pb-4">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-wider text-blue-400 mb-1">
            Server-Side Gemini Synthesis · Strict-English Gatekeeper
          </p>
          <h1 className="text-xl font-semibold text-foreground tracking-tight">
            Synthetic Dataset Synthesizer & Language Auditor
          </h1>
          <p className="text-xs text-muted-foreground mt-1 max-w-2xl">
            Generate domain-locked <code className="text-foreground">train.jsonl</code> and{' '}
            <code className="text-foreground">eval.jsonl</code> splits, strip non-English leakage while preserving valid code syntax, and inspect per-sample metrics.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setShowManualAudit((v) => !v)}
            className="px-3 py-1.5 rounded-md bg-secondary hover:bg-accent border border-border text-xs text-foreground flex items-center gap-1.5 cursor-pointer transition-colors"
          >
            <Plus className="w-3.5 h-3.5" />
            Test Gatekeeper
          </button>
          <button
            type="button"
            onClick={handleReAuditAll}
            disabled={isAuditing || samples.length === 0}
            className="px-3 py-1.5 rounded-md bg-secondary hover:bg-accent border border-border text-xs text-foreground flex items-center gap-1.5 cursor-pointer disabled:opacity-50 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isAuditing ? 'animate-spin' : ''}`} />
            Re-Audit All
          </button>
        </div>
      </div>

      {/* Feedback Alerts */}
      {errorMsg && (
        <div className="bg-red-950/40 border border-red-500/40 rounded-lg px-4 py-3 text-xs text-red-200 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold text-red-300">Server Request Error</div>
            <div className="mt-0.5">{errorMsg}</div>
          </div>
        </div>
      )}

      {statusNotice && (
        <div className="bg-emerald-950/35 border border-emerald-500/35 rounded-lg px-4 py-2.5 text-xs text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          <span>{statusNotice}</span>
        </div>
      )}

      {/* Synthesis Form Panel */}
      <div className="bg-card border border-border rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-blue-400" />
            <h2 className="text-sm font-semibold text-foreground">
              {profile.code}: {profile.shortTitle} Generator
            </h2>
          </div>
          <span className="text-[11px] font-mono text-muted-foreground">
            {mode === 'english'
              ? '100% English Prose'
              : mode === 'code'
                ? `Languages: ${selectedLanguages.join(', ')}`
                : `${hybridCodeWeight}% [MODE:CODE] / ${100 - hybridCodeWeight}% [MODE:ENGLISH]`}
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-6 space-y-1.5">
            <label htmlFor="synth-topic" className="text-xs font-medium text-foreground">
              Domain Theme, Writing Seed, or Engineering Task
            </label>
            <input
              id="synth-topic"
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              placeholder="Enter domain theme or coding problem family..."
              className="w-full bg-input border border-border rounded-md px-3 py-2 text-xs text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
            />
          </div>

          <div className="lg:col-span-4 space-y-1.5">
            <label htmlFor="synth-style" className="text-xs font-medium text-foreground">
              Style / Structural Focus
            </label>
            <input
              id="synth-style"
              type="text"
              value={style}
              onChange={(e) => setStyle(e.target.value)}
              placeholder="e.g., unit-tested diffs or subtext-rich dialogue"
              className="w-full bg-input border border-border rounded-md px-3 py-2 text-xs text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
            />
          </div>

          <div className="lg:col-span-2 space-y-1.5">
            <label htmlFor="synth-count" className="text-xs font-medium text-foreground">
              Batch Size
            </label>
            <select
              id="synth-count"
              value={sampleCount}
              onChange={(e) => setSampleCount(Number(e.target.value))}
              className="w-full bg-input border border-border rounded-md px-2.5 py-2 text-xs font-mono text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
            >
              {[2, 4, 6, 8, 10].map((n) => (
                <option key={n} value={n}>
                  {n} samples
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="text-[11px] text-muted-foreground">
            Every synthesized pair automatically passes the server-side Strict-English Gatekeeper and 80/20 train/eval splitting.
          </div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={handleGenerateBenchmarks}
              disabled={isGeneratingBench}
              className="px-3.5 py-2 rounded-md bg-secondary hover:bg-accent border border-border text-xs font-medium text-foreground flex items-center gap-2 cursor-pointer disabled:opacity-50 transition-colors"
            >
              {isGeneratingBench ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <FlaskConical className="w-3.5 h-3.5 text-emerald-400" />
              )}
              Synthesize Eval Benchmarks
            </button>
            <button
              type="button"
              onClick={handleSynthesize}
              disabled={isSynthesizing || !topic.trim()}
              className="px-4 py-2 rounded-md bg-primary hover:bg-blue-600 text-xs font-medium text-white flex items-center gap-2 cursor-pointer disabled:opacity-50 transition-colors"
            >
              {isSynthesizing ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              {isSynthesizing ? 'Synthesizing & Auditing...' : `Synthesize ${sampleCount} Samples`}
            </button>
          </div>
        </div>
      </div>

      {/* Optional Manual Strict-English Gatekeeper Tester */}
      {showManualAudit && (
        <div className="bg-card border border-blue-500/35 rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-blue-400" />
              <h3 className="text-xs font-semibold text-foreground">
                Manual Strict-English Gatekeeper Test (Paste Custom Prompt / Response)
              </h3>
            </div>
            <button
              type="button"
              onClick={() => setShowManualAudit(false)}
              className="text-xs text-muted-foreground hover:text-foreground cursor-pointer"
            >
              Close
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <textarea
              rows={3}
              value={manualPrompt}
              onChange={(e) => setManualPrompt(e.target.value)}
              placeholder="Paste user prompt (try adding non-English characters or a translation phrase to test stripping/rejection)..."
              className="bg-input border border-border rounded-md p-2.5 text-xs font-mono text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
            />
            <textarea
              rows={3}
              value={manualResponse}
              onChange={(e) => setManualResponse(e.target.value)}
              placeholder="Paste assistant response (with or without fenced code blocks)..."
              className="bg-input border border-border rounded-md p-2.5 text-xs font-mono text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
            />
          </div>
          <div className="flex justify-end">
            <button
              type="button"
              onClick={handleManualAuditAdd}
              disabled={isAuditing || !manualPrompt.trim() || !manualResponse.trim()}
              className="px-3.5 py-1.5 rounded-md bg-primary hover:bg-blue-600 text-xs font-medium text-white cursor-pointer disabled:opacity-50"
            >
              Run Gatekeeper & Add Sample
            </button>
          </div>
        </div>
      )}

      {/* Dataset Metrics Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-card border border-border rounded-lg p-3.5">
          <div className="text-[11px] text-muted-foreground">Audit Pass Rate</div>
          <div className="text-lg font-semibold tabular-num text-emerald-400 mt-0.5">
            {samples.length > 0 ? Math.round((stats.passed / samples.length) * 100) : 0}%
          </div>
          <div className="text-[11px] font-mono text-muted-foreground tabular-num">
            {stats.passed} passed · {stats.failed} failed
          </div>
        </div>

        <div className="bg-card border border-border rounded-lg p-3.5">
          <div className="text-[11px] text-muted-foreground">Verified Splits</div>
          <div className="text-lg font-semibold tabular-num text-foreground mt-0.5">
            {stats.trainCount} / {stats.evalCount}
          </div>
          <div className="text-[11px] font-mono text-muted-foreground">train.jsonl / eval.jsonl</div>
        </div>

        <div className="bg-card border border-border rounded-lg p-3.5">
          <div className="text-[11px] text-muted-foreground">Dataset Token Volume</div>
          <div className="text-lg font-semibold tabular-num text-foreground mt-0.5">
            {stats.totalTokens.toLocaleString()}
          </div>
          <div className="text-[11px] font-mono text-muted-foreground">estimated BPE tokens</div>
        </div>

        <div className="bg-card border border-border rounded-lg p-3.5">
          <div className="text-[11px] text-muted-foreground">Mean English / Code Ratio</div>
          <div className="text-lg font-semibold tabular-num text-blue-400 mt-0.5">
            {stats.avgEnglishRatio}% / {stats.avgCodeRatio}%
          </div>
          <div className="h-1.5 w-full bg-secondary rounded-full overflow-hidden flex mt-1.5">
            <div className="bg-emerald-500" style={{ width: `${stats.avgEnglishRatio}%` }} />
            <div className="bg-blue-500" style={{ width: `${stats.avgCodeRatio}%` }} />
          </div>
        </div>
      </div>

      {/* Live Inspector: Interactive Table & JSONL Viewer */}
      <div className="bg-card border border-border rounded-lg overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-border bg-secondary/40">
          <div className="flex items-center gap-1.5">
            {(
              [
                ['table', `Inspector Table (${samples.length})`],
                ['train_jsonl', `train.jsonl (${stats.trainCount})`],
                ['eval_jsonl', `eval.jsonl (${stats.evalCount})`],
                ['benchmarks', `benchmark_prompts.jsonl (${benchmarks.length})`],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setInspectorView(key)}
                className={`px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                  inspectorView === key
                    ? 'bg-primary text-white'
                    : 'text-muted-foreground hover:text-foreground hover:bg-secondary'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {inspectorView === 'table' ? (
            <div className="flex items-center gap-1.5 text-[11px] font-mono">
              {(['all', 'passed', 'failed', 'train', 'eval'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilter(f)}
                  className={`px-2 py-1 rounded border cursor-pointer transition-colors ${
                    filter === f
                      ? 'bg-accent border-primary/50 text-foreground'
                      : 'border-border text-muted-foreground hover:text-foreground'
                  }`}
                >
                  {f.toUpperCase()}
                </button>
              ))}
            </div>
          ) : (
            <button
              type="button"
              onClick={handleCopyJsonl}
              className="px-2.5 py-1.5 rounded-md bg-secondary hover:bg-accent border border-border text-xs text-foreground flex items-center gap-1.5 cursor-pointer"
            >
              {copiedJsonl ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copiedJsonl ? 'Copied JSONL' : 'Copy JSONL'}
            </button>
          )}
        </div>

        {inspectorView === 'table' ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-border text-[11px] text-muted-foreground text-left bg-[#0D1119]">
                  <th className="py-2.5 px-3 w-8" />
                  <th className="py-2.5 px-3 font-medium">Sample & Prompt Preview</th>
                  <th className="py-2.5 px-3 font-medium">Split</th>
                  <th className="py-2.5 px-3 font-medium text-right">Tokens</th>
                  <th className="py-2.5 px-3 font-medium w-40">English / Code Ratio</th>
                  <th className="py-2.5 px-3 font-medium">Audit Status</th>
                  <th className="py-2.5 px-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/70">
                {filteredSamples.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-10 text-center text-muted-foreground">
                      No samples match this filter. Synthesize a new batch above.
                    </td>
                  </tr>
                ) : (
                  filteredSamples.map((s) => {
                    const isExpanded = expandedId === s.id;
                    return (
                      <React.Fragment key={s.id}>
                        <tr className="hover:bg-secondary/30 transition-colors">
                          <td className="py-2.5 px-3">
                            <button
                              type="button"
                              onClick={() => setExpandedId(isExpanded ? null : s.id)}
                              className="text-muted-foreground hover:text-foreground cursor-pointer"
                              aria-label="Toggle sample details"
                            >
                              {isExpanded ? (
                                <ChevronDown className="w-4 h-4" />
                              ) : (
                                <ChevronRight className="w-4 h-4" />
                              )}
                            </button>
                          </td>
                          <td className="py-2.5 px-3 max-w-md">
                            <div className="flex items-center gap-2 font-mono text-[10px] text-muted-foreground mb-0.5">
                              <span className="text-blue-400">{s.taskTag}</span>
                              {s.language && <span>· {s.language}</span>}
                              <span>· {s.id}</span>
                            </div>
                            <div className="text-foreground truncate">{s.prompt}</div>
                          </td>
                          <td className="py-2.5 px-3">
                            <button
                              type="button"
                              onClick={() => onToggleSplit(s.id)}
                              title="Click to toggle train/eval split"
                              className={`font-mono text-[11px] px-2 py-0.5 rounded border cursor-pointer ${
                                s.split === 'eval'
                                  ? 'border-blue-500/40 bg-blue-500/10 text-blue-300'
                                  : 'border-border bg-secondary text-foreground/85'
                              }`}
                            >
                              {s.split}
                            </button>
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono tabular-num text-foreground">
                            {s.tokenCount}
                          </td>
                          <td className="py-2.5 px-3">
                            <div className="flex items-center justify-between text-[10px] font-mono tabular-num text-muted-foreground mb-1">
                              <span>EN {s.englishRatio}%</span>
                              <span>CODE {s.codeRatio}%</span>
                            </div>
                            <div className="h-1.5 w-full bg-secondary rounded-sm overflow-hidden flex">
                              <div
                                className="bg-emerald-500"
                                style={{ width: `${s.englishRatio}%` }}
                              />
                              <div
                                className="bg-blue-500"
                                style={{ width: `${s.codeRatio}%` }}
                              />
                            </div>
                          </td>
                          <td className="py-2.5 px-3">
                            <div className="flex items-center gap-1.5 font-mono text-[11px]">
                              {s.auditPassed ? (
                                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                              ) : (
                                <XCircle className="w-3.5 h-3.5 text-red-400 shrink-0" />
                              )}
                              <span
                                className={
                                  s.auditPassed ? 'text-emerald-400' : 'text-red-400'
                                }
                              >
                                {s.auditPassed ? 'PASS' : 'FAIL'}
                              </span>
                              {s.cleanedNonEnglishCount > 0 && (
                                <span className="text-[10px] text-amber-400">
                                  (-{s.cleanedNonEnglishCount} ch)
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            <button
                              type="button"
                              onClick={() => onDeleteSample(s.id)}
                              className="p-1 text-muted-foreground hover:text-red-400 cursor-pointer"
                              aria-label="Delete sample"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </td>
                        </tr>

                        {isExpanded && (
                          <tr className="bg-[#0B0E14]">
                            <td colSpan={7} className="p-4 border-t border-border/60">
                              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                                <div className="space-y-2">
                                  <div className="text-[11px] font-mono text-muted-foreground uppercase">
                                    Prompt
                                  </div>
                                  <pre className="p-3 rounded-md bg-card border border-border text-xs font-mono text-foreground whitespace-pre-wrap leading-relaxed">
                                    {s.prompt}
                                  </pre>
                                  <div className="text-[11px] font-mono text-muted-foreground uppercase pt-1">
                                    Gatekeeper Audit Notes
                                  </div>
                                  <ul className="space-y-1 text-xs">
                                    {s.auditNotes.map((note, idx) => (
                                      <li
                                        key={idx}
                                        className={`font-mono text-[11px] ${
                                          s.auditPassed ? 'text-emerald-300' : 'text-amber-300'
                                        }`}
                                      >
                                        • {note}
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                                <div className="space-y-2">
                                  <div className="text-[11px] font-mono text-muted-foreground uppercase">
                                    Audited Assistant Response
                                  </div>
                                  <pre className="p-3 rounded-md bg-card border border-border text-xs font-mono text-slate-200 whitespace-pre-wrap overflow-x-auto max-h-72 custom-scrollbar leading-relaxed">
                                    {s.response}
                                  </pre>
                                </div>
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-4 bg-[#090C11]">
            <div className="flex items-center gap-2 text-[11px] font-mono text-muted-foreground mb-2">
              <FileJson className="w-3.5 h-3.5 text-blue-400" />
              <span>
                {inspectorView === 'train_jsonl'
                  ? 'train.jsonl — verified passed training examples'
                  : inspectorView === 'eval_jsonl'
                    ? 'eval.jsonl — verified held-out evaluation examples'
                    : 'benchmark_prompts.jsonl — domain-locked evaluation suite'}
              </span>
            </div>
            <pre className="text-[11px] font-mono text-slate-300 overflow-x-auto max-h-[480px] custom-scrollbar whitespace-pre leading-relaxed">
              {activeJsonlText || '# No records available for this split yet.'}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
};
