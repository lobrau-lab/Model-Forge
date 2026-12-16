export type SpecializationMode = 'english' | 'code' | 'hybrid';

export type ProgrammingLanguage =
  | 'Python'
  | 'Zsh/Bash'
  | 'Swift'
  | 'C/C++'
  | 'Rust'
  | 'TypeScript/JavaScript'
  | 'SQL';

export type ScriptFamilyKey =
  | 'cjk'
  | 'cyrillic'
  | 'arabic'
  | 'devanagari'
  | 'sea'
  | 'other';

export type VocabScriptFilter = Record<ScriptFamilyKey, boolean>;

export type HardwarePreset = 'cuda' | 'mlx';

export type TrainingMethod = 'lora' | 'qlora' | 'full_sft' | 'dpo';

export type WorkbenchTab = 'specialization' | 'pruner' | 'synthesizer' | 'training';

export interface ScriptFamilySpec {
  key: ScriptFamilyKey;
  label: string;
  unicodeRanges: string;
  description: string;
  pythonRegex: string;
}

export interface BaseModelSpec {
  id: string;
  name: string;
  hfRepo: string;
  family: string;
  totalParamsB: number;
  vocabSize: number;
  hiddenSize: number;
  tiedEmbeddings: boolean;
  numLayers: number;
  defaultContextLen: number;
  tokenBreakdown: {
    english: number;
    code: number;
    specialAndByte: number;
    cjk: number;
    cyrillic: number;
    arabic: number;
    devanagari: number;
    sea: number;
    other: number;
  };
}

export interface PruneEstimation {
  originalVocab: number;
  prunedVocab: number;
  removedTokens: number;
  removedPct: number;
  matricesCount: number;
  paramsRemoved: number;
  paramsRemovedMillions: number;
  freedWeightsBf16Gb: number;
  freedWeights4BitGb: number;
  freedLogitsBufferGb: number;
  totalTrainingVramFreedGb: number;
  baselineLoraRank: number;
  recommendedLoraRank: number;
  recommendedLoraAlpha: number;
  baselineMaxSeqLen: number;
  recommendedMaxSeqLen: number;
}

export interface AuditedSample {
  id: string;
  mode: SpecializationMode;
  taskTag: string;
  language?: string;
  split: 'train' | 'eval';
  system: string;
  prompt: string;
  response: string;
  tokenCount: number;
  englishRatio: number;
  codeRatio: number;
  auditPassed: boolean;
  auditNotes: string[];
  cleanedNonEnglishCount: number;
  syntaxValid: boolean;
  createdAt: string;
}

export interface BenchmarkPrompt {
  id: string;
  mode: SpecializationMode;
  category: string;
  language?: string;
  prompt: string;
  rubric: string;
}

export interface TrainingConfig {
  hardware: HardwarePreset;
  method: TrainingMethod;
  learningRate: number;
  batchSize: number;
  gradAccumSteps: number;
  maxSeqLen: number;
  epochs: number;
  loraRank: number;
  loraAlpha: number;
  loraDropout: number;
  gradCheckpoint: boolean;
  maskPrompt: boolean;
  warmupRatio: number;
  outputDir: string;
}
