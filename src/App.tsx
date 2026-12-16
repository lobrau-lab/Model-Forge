import React, { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  Code2,
  Cpu,
  Database,
  Download,
  Layers,
  Menu,
  Scissors,
  Sliders,
  X,
} from 'lucide-react';
import {
  BASE_MODELS,
  DEFAULT_SCRIPT_FILTERS,
  DEFAULT_TRAINING_CONFIG,
  MODE_PROFILES,
  estimateVocabPruning,
  getStarterBenchmarks,
  getStarterSamples,
} from '@/lib/workbench/catalog';
import { exportLocalBundleZip } from '@/lib/workbench/generators';
import {
  AuditedSample,
  BenchmarkPrompt,
  ProgrammingLanguage,
  ScriptFamilyKey,
  SpecializationMode,
  TrainingConfig,
  VocabScriptFilter,
  WorkbenchTab,
} from '@/lib/workbench/types';
import { SpecializationStudio } from '@/components/workbench/SpecializationStudio';
import { VocabPrunerView } from '@/components/workbench/VocabPrunerView';
import { DatasetSynthesizerView } from '@/components/workbench/DatasetSynthesizerView';
import { TrainingExportView } from '@/components/workbench/TrainingExportView';

const STORAGE_KEY = 'model_forge_specialization_workbench_v1';

const DEFAULT_LANGUAGES: ProgrammingLanguage[] = [
  'Python',
  'Zsh/Bash',
  'Swift',
  'Rust',
  'TypeScript/JavaScript',
  'SQL',
];

const NAV_TABS: Array<{ id: WorkbenchTab; label: string; icon: React.ReactNode }> = [
  { id: 'specialization', label: 'Specialization', icon: <Layers className="w-3.5 h-3.5" /> },
  { id: 'pruner', label: 'Vocab Pruner', icon: <Scissors className="w-3.5 h-3.5" /> },
  { id: 'synthesizer', label: 'Dataset Synth', icon: <Database className="w-3.5 h-3.5" /> },
  { id: 'training', label: 'Train & Export', icon: <Sliders className="w-3.5 h-3.5" /> },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('specialization');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [mode, setMode] = useState<SpecializationMode>('hybrid');
  const [baseModelId, setBaseModelId] = useState<string>(BASE_MODELS[0].id);
  const [selectedLanguages, setSelectedLanguages] =
    useState<ProgrammingLanguage[]>(DEFAULT_LANGUAGES);
  const [hybridCodeWeight, setHybridCodeWeight] = useState<number>(70);
  const [scriptFilters, setScriptFilters] = useState<VocabScriptFilter>(DEFAULT_SCRIPT_FILTERS);
  const [trainingConfig, setTrainingConfig] = useState<TrainingConfig>(DEFAULT_TRAINING_CONFIG);
  const [isExporting, setIsExporting] = useState(false);

  const [samplesByMode, setSamplesByMode] = useState<Record<SpecializationMode, AuditedSample[]>>(
    () => ({
      english: getStarterSamples('english', DEFAULT_LANGUAGES),
      code: getStarterSamples('code', DEFAULT_LANGUAGES),
      hybrid: getStarterSamples('hybrid', DEFAULT_LANGUAGES),
    })
  );

  const [benchmarksByMode, setBenchmarksByMode] = useState<
    Record<SpecializationMode, BenchmarkPrompt[]>
  >(() => ({
    english: getStarterBenchmarks('english', DEFAULT_LANGUAGES),
    code: getStarterBenchmarks('code', DEFAULT_LANGUAGES),
    hybrid: getStarterBenchmarks('hybrid', DEFAULT_LANGUAGES),
  }));

  // Hydrate saved workbench state from localStorage safely
  useEffect(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed.mode === 'english' || parsed.mode === 'code' || parsed.mode === 'hybrid') {
        setMode(parsed.mode);
      }
      if (typeof parsed.baseModelId === 'string' && BASE_MODELS.some((m) => m.id === parsed.baseModelId)) {
        setBaseModelId(parsed.baseModelId);
      }
      if (Array.isArray(parsed.selectedLanguages) && parsed.selectedLanguages.length > 0) {
        setSelectedLanguages(parsed.selectedLanguages);
      }
      if (typeof parsed.hybridCodeWeight === 'number') {
        setHybridCodeWeight(Math.max(10, Math.min(90, parsed.hybridCodeWeight)));
      }
      if (parsed.scriptFilters && typeof parsed.scriptFilters === 'object') {
        setScriptFilters({ ...DEFAULT_SCRIPT_FILTERS, ...parsed.scriptFilters });
      }
      if (parsed.trainingConfig && typeof parsed.trainingConfig === 'object') {
        setTrainingConfig({ ...DEFAULT_TRAINING_CONFIG, ...parsed.trainingConfig });
      }
      if (parsed.samplesByMode && typeof parsed.samplesByMode === 'object') {
        setSamplesByMode((prev) => ({ ...prev, ...parsed.samplesByMode }));
      }
      if (parsed.benchmarksByMode && typeof parsed.benchmarksByMode === 'object') {
        setBenchmarksByMode((prev) => ({ ...prev, ...parsed.benchmarksByMode }));
      }
    } catch {
      // Ignore corrupted local storage cache
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          mode,
          baseModelId,
          selectedLanguages,
          hybridCodeWeight,
          scriptFilters,
          trainingConfig,
          samplesByMode,
          benchmarksByMode,
        })
      );
    } catch {
      // Ignore quota errors
    }
  }, [
    mode,
    baseModelId,
    selectedLanguages,
    hybridCodeWeight,
    scriptFilters,
    trainingConfig,
    samplesByMode,
    benchmarksByMode,
  ]);

  const baseModel = useMemo(
    () => BASE_MODELS.find((m) => m.id === baseModelId) ?? BASE_MODELS[0],
    [baseModelId]
  );

  const estimation = useMemo(
    () => estimateVocabPruning(baseModel, scriptFilters),
    [baseModel, scriptFilters]
  );

  const activeSamples = samplesByMode[mode];
  const activeBenchmarks = benchmarksByMode[mode];
  const activeProfile = MODE_PROFILES[mode];

  const datasetSummary = useMemo(() => {
    const totalTokens = activeSamples.reduce((sum, s) => sum + s.tokenCount, 0);
    const passed = activeSamples.filter((s) => s.auditPassed);
    const trainCount = passed.filter((s) => s.split === 'train').length;
    const evalCount = passed.filter((s) => s.split === 'eval').length;
    const passRate =
      activeSamples.length > 0 ? Math.round((passed.length / activeSamples.length) * 100) : 0;
    const avgCode =
      activeSamples.length > 0
        ? Math.round(activeSamples.reduce((sum, s) => sum + s.codeRatio, 0) / activeSamples.length)
        : 0;
    return {
      totalTokens,
      totalSamples: activeSamples.length,
      trainCount,
      evalCount,
      passRate,
      avgCode,
      avgEnglish: 100 - avgCode,
    };
  }, [activeSamples]);

  const handleToggleLanguage = (lang: ProgrammingLanguage) => {
    setSelectedLanguages((prev) => {
      if (prev.includes(lang)) {
        // Keep at least 1 language selected
        return prev.length > 1 ? prev.filter((l) => l !== lang) : prev;
      }
      return [...prev, lang];
    });
  };

  const handleToggleScriptFilter = (key: ScriptFamilyKey) => {
    setScriptFilters((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleSetAllFilters = (pruneAll: boolean) => {
    setScriptFilters({
      cjk: pruneAll,
      cyrillic: pruneAll,
      arabic: pruneAll,
      devanagari: pruneAll,
      sea: pruneAll,
      other: pruneAll,
    });
  };

  const handleConfigChange = (patch: Partial<TrainingConfig>) => {
    setTrainingConfig((prev) => ({ ...prev, ...patch }));
  };

  const handleApplyReallocation = (rank: number, alpha: number, maxSeqLen: number) => {
    setTrainingConfig((prev) => ({
      ...prev,
      loraRank: rank,
      loraAlpha: alpha,
      maxSeqLen,
    }));
  };

  const handleAddSamples = (newSamples: AuditedSample[]) => {
    setSamplesByMode((prev) => ({
      ...prev,
      [mode]: [...newSamples, ...prev[mode]],
    }));
  };

  const handleReplaceSamples = (updated: AuditedSample[]) => {
    setSamplesByMode((prev) => ({
      ...prev,
      [mode]: updated,
    }));
  };

  const handleDeleteSample = (id: string) => {
    setSamplesByMode((prev) => ({
      ...prev,
      [mode]: prev[mode].filter((s) => s.id !== id),
    }));
  };

  const handleToggleSplit = (id: string) => {
    setSamplesByMode((prev) => ({
      ...prev,
      [mode]: prev[mode].map((s) =>
        s.id === id ? { ...s, split: s.split === 'train' ? 'eval' : 'train' } : s
      ),
    }));
  };

  const handleReplaceBenchmarks = (updated: BenchmarkPrompt[]) => {
    setBenchmarksByMode((prev) => ({
      ...prev,
      [mode]: updated,
    }));
  };

  const handleExportBundle = async () => {
    setIsExporting(true);
    try {
      await exportLocalBundleZip({
        mode,
        model: baseModel,
        filters: scriptFilters,
        languages: selectedLanguages,
        hybridCodeWeight,
        estimation,
        config: trainingConfig,
        samples: activeSamples,
        benchmarks: activeBenchmarks,
      });
    } finally {
      setIsExporting(false);
    }
  };

  const modeIcon =
    mode === 'english' ? (
      <BookOpen className="w-3.5 h-3.5 text-emerald-400" />
    ) : mode === 'code' ? (
      <Code2 className="w-3.5 h-3.5 text-blue-400" />
    ) : (
      <Layers className="w-3.5 h-3.5 text-blue-400" />
    );

  return (
    <div className="min-h-screen flex flex-col bg-background text-foreground">
      {/* Top Navigation Bar — 3 Clean Zones */}
      <header className="h-14 border-b border-border bg-[#0D1119] sticky top-0 z-30 px-4 lg:px-5 flex items-center justify-between gap-4">
        {/* Left: Brand Wordmark + Mobile Sidebar Toggle */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => setSidebarOpen((v) => !v)}
            className="lg:hidden p-1.5 rounded-md border border-border text-muted-foreground hover:text-foreground cursor-pointer"
            aria-label="Toggle telemetry sidebar"
          >
            {sidebarOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-md bg-primary/15 border border-primary/40 flex items-center justify-center text-blue-400">
              <Cpu className="w-4 h-4" />
            </div>
            <div className="leading-tight">
              <div className="text-sm font-semibold tracking-tight text-foreground">
                Model Forge
              </div>
              <div className="text-[10px] font-mono text-muted-foreground hidden sm:block">
                LLM Specialization Workbench
              </div>
            </div>
          </div>
        </div>

        {/* Center: 4 Single-Line Navigation Links */}
        <nav className="flex items-center gap-1 overflow-x-auto" aria-label="Workbench sections">
          {NAV_TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium whitespace-nowrap flex items-center gap-1.5 transition-colors cursor-pointer ${
                  active
                    ? 'bg-accent text-foreground border border-border'
                    : 'text-muted-foreground hover:text-foreground hover:bg-secondary/60 border border-transparent'
                }`}
              >
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right: Single Primary Export CTA */}
        <button
          type="button"
          onClick={handleExportBundle}
          disabled={isExporting}
          className="px-3.5 py-1.5 rounded-md bg-primary hover:bg-blue-600 text-xs font-medium text-white flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60 transition-colors"
        >
          <Download className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">
            {isExporting ? 'Bundling...' : 'Export Bundle .zip'}
          </span>
          <span className="sm:hidden">Export</span>
        </button>
      </header>

      {/* Main Body: Persistent Sidebar + Active Workbench Canvas */}
      <div className="flex-1 flex min-h-0 relative">
        {/* Persistent Sidebar */}
        <aside
          className={`${
            sidebarOpen ? 'translate-x-0' : '-translate-x-full'
          } lg:translate-x-0 fixed lg:static inset-y-14 left-0 z-20 w-72 shrink-0 bg-[#0E131D] border-r border-border overflow-y-auto custom-scrollbar transition-transform duration-150`}
        >
          <div className="p-4 space-y-5">
            {/* Active Specialization Mode */}
            <div className="space-y-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                Active Specialization Mode
              </div>
              <div className="bg-card border border-border rounded-md p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5">
                    {modeIcon}
                    <span className="text-xs font-mono font-semibold text-blue-400">
                      {activeProfile.code}
                    </span>
                  </div>
                  <span className="text-[10px] font-mono text-emerald-400">DOMAIN-LOCKED</span>
                </div>
                <div className="text-xs font-semibold text-foreground leading-snug">
                  {activeProfile.shortTitle}
                </div>
                {mode === 'hybrid' && (
                  <div className="text-[11px] font-mono text-muted-foreground tabular-num">
                    Mix: {hybridCodeWeight}% Code / {100 - hybridCodeWeight}% English
                  </div>
                )}
                {mode !== 'english' && (
                  <div className="text-[11px] font-mono text-muted-foreground truncate">
                    {selectedLanguages.join(', ')}
                  </div>
                )}

                {/* Quick Mode Switcher */}
                <div className="grid grid-cols-3 gap-1 pt-2 border-t border-border">
                  {(
                    [
                      ['english', 'Mode A'],
                      ['code', 'Mode B'],
                      ['hybrid', 'Mode C'],
                    ] as const
                  ).map(([m, label]) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMode(m)}
                      className={`py-1 rounded text-[11px] font-mono cursor-pointer transition-colors ${
                        mode === m
                          ? 'bg-primary text-white font-semibold'
                          : 'bg-secondary text-muted-foreground hover:text-foreground'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Estimated Parameter & VRAM Savings */}
            <div className="space-y-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                Estimated Pruning Savings
              </div>
              <div className="bg-card border border-border rounded-md p-3 space-y-2.5">
                <div>
                  <div className="text-[11px] text-muted-foreground">Target Base Model</div>
                  <div className="text-xs font-mono font-medium text-foreground truncate mt-0.5">
                    {baseModel.name}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-2 border-t border-border">
                  <div>
                    <div className="text-[10px] text-muted-foreground">Params Removed</div>
                    <div className="text-sm font-semibold font-mono tabular-num text-foreground">
                      -{estimation.paramsRemovedMillions.toFixed(0)}M
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-muted-foreground">VRAM Freed</div>
                    <div className="text-sm font-semibold font-mono tabular-num text-emerald-400">
                      +{estimation.totalTrainingVramFreedGb.toFixed(2)} GB
                    </div>
                  </div>
                </div>

                <div className="pt-2 border-t border-border space-y-1 text-[11px] font-mono tabular-num">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Vocab</span>
                    <span className="text-foreground">
                      {(estimation.originalVocab / 1000).toFixed(0)}K →{' '}
                      <span className="text-emerald-400">
                        {(estimation.prunedVocab / 1000).toFixed(1)}K
                      </span>
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Reduction</span>
                    <span className="text-amber-400">-{estimation.removedPct.toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Rec. Adapter</span>
                    <span className="text-blue-400">
                      r={estimation.recommendedLoraRank} · {(estimation.recommendedMaxSeqLen / 1024).toFixed(0)}K
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Dataset Token Counts */}
            <div className="space-y-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                Dataset & Audit Metrics
              </div>
              <div className="bg-card border border-border rounded-md p-3 space-y-2.5">
                <div className="flex items-baseline justify-between">
                  <span className="text-[11px] text-muted-foreground">Dataset Tokens</span>
                  <span className="text-base font-semibold font-mono tabular-num text-foreground">
                    {datasetSummary.totalTokens.toLocaleString()}
                  </span>
                </div>

                <div className="space-y-1 text-[11px] font-mono tabular-num pt-2 border-t border-border">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">train.jsonl</span>
                    <span className="text-foreground">{datasetSummary.trainCount} verified</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">eval.jsonl</span>
                    <span className="text-foreground">{datasetSummary.evalCount} verified</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">benchmarks</span>
                    <span className="text-foreground">{activeBenchmarks.length} prompts</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Strict-EN Pass</span>
                    <span className="text-emerald-400">{datasetSummary.passRate}%</span>
                  </div>
                </div>

                <div className="pt-2 border-t border-border">
                  <div className="flex justify-between text-[10px] font-mono text-muted-foreground mb-1 tabular-num">
                    <span>English {datasetSummary.avgEnglish}%</span>
                    <span>Code {datasetSummary.avgCode}%</span>
                  </div>
                  <div className="h-1.5 w-full rounded-sm bg-secondary overflow-hidden flex">
                    <div
                      className="bg-emerald-500"
                      style={{ width: `${datasetSummary.avgEnglish}%` }}
                    />
                    <div
                      className="bg-blue-500"
                      style={{ width: `${datasetSummary.avgCode}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Active Hardware Target Summary */}
            <div className="space-y-2">
              <div className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                Training Target
              </div>
              <div className="bg-card border border-border rounded-md p-3 text-[11px] font-mono space-y-1 tabular-num">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Backend</span>
                  <span className="text-foreground">
                    {trainingConfig.hardware === 'mlx' ? 'Apple MLX' : 'NVIDIA CUDA'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Method</span>
                  <span className="text-blue-400 uppercase">{trainingConfig.method}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">LoRA / Seq</span>
                  <span className="text-foreground">
                    r={trainingConfig.loraRank} · {(trainingConfig.maxSeqLen / 1024).toFixed(0)}K
                  </span>
                </div>
              </div>
            </div>
          </div>
        </aside>

        {/* Mobile Backdrop */}
        {sidebarOpen && (
          <div
            className="fixed inset-0 bg-black/50 z-10 lg:hidden"
            onClick={() => setSidebarOpen(false)}
          />
        )}

        {/* Active Studio Content */}
        <main className="flex-1 min-w-0 overflow-y-auto custom-scrollbar">
          <div className="max-w-[1320px] mx-auto p-5 lg:p-7">
            {activeTab === 'specialization' && (
              <SpecializationStudio
                mode={mode}
                onModeChange={setMode}
                selectedLanguages={selectedLanguages}
                onToggleLanguage={handleToggleLanguage}
                hybridCodeWeight={hybridCodeWeight}
                onHybridCodeWeightChange={setHybridCodeWeight}
                baseModel={baseModel}
                onBaseModelChange={setBaseModelId}
                scriptFilters={scriptFilters}
                estimation={estimation}
                onGoToTab={(t) => setActiveTab(t)}
              />
            )}

            {activeTab === 'pruner' && (
              <VocabPrunerView
                mode={mode}
                baseModel={baseModel}
                onBaseModelChange={setBaseModelId}
                scriptFilters={scriptFilters}
                onToggleScriptFilter={handleToggleScriptFilter}
                onSetAllFilters={handleSetAllFilters}
                estimation={estimation}
                onApplyReallocation={handleApplyReallocation}
              />
            )}

            {activeTab === 'synthesizer' && (
              <DatasetSynthesizerView
                mode={mode}
                selectedLanguages={selectedLanguages}
                hybridCodeWeight={hybridCodeWeight}
                samples={activeSamples}
                onAddSamples={handleAddSamples}
                onReplaceSamples={handleReplaceSamples}
                onDeleteSample={handleDeleteSample}
                onToggleSplit={handleToggleSplit}
                benchmarks={activeBenchmarks}
                onReplaceBenchmarks={handleReplaceBenchmarks}
              />
            )}

            {activeTab === 'training' && (
              <TrainingExportView
                mode={mode}
                baseModel={baseModel}
                scriptFilters={scriptFilters}
                selectedLanguages={selectedLanguages}
                hybridCodeWeight={hybridCodeWeight}
                estimation={estimation}
                config={trainingConfig}
                onConfigChange={handleConfigChange}
                samples={activeSamples}
                benchmarks={activeBenchmarks}
                onExportBundle={handleExportBundle}
                isExporting={isExporting}
              />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
