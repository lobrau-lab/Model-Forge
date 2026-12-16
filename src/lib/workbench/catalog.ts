import {
  AuditedSample,
  BaseModelSpec,
  BenchmarkPrompt,
  ProgrammingLanguage,
  PruneEstimation,
  ScriptFamilyKey,
  ScriptFamilySpec,
  SpecializationMode,
  TrainingConfig,
  VocabScriptFilter,
} from './types';

export const PROGRAMMING_LANGUAGES: ProgrammingLanguage[] = [
  'Python',
  'Zsh/Bash',
  'Swift',
  'C/C++',
  'Rust',
  'TypeScript/JavaScript',
  'SQL',
];

export const SCRIPT_FAMILIES: ScriptFamilySpec[] = [
  {
    key: 'cjk',
    label: 'CJK / Han / Kana / Hangul',
    unicodeRanges: 'U+3040–30FF, U+3400–4DBF, U+4E00–9FFF, U+AC00–D7AF',
    description: 'Chinese, Japanese, and Korean ideographs, syllabaries, and CJK punctuation.',
    pythonRegex: r`[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]`,
  },
  {
    key: 'cyrillic',
    label: 'Cyrillic',
    unicodeRanges: 'U+0400–052F',
    description: 'Russian, Ukrainian, Bulgarian, Serbian, and extended Cyrillic script tokens.',
    pythonRegex: r`[\u0400-\u052f]`,
  },
  {
    key: 'arabic',
    label: 'Arabic & Persian',
    unicodeRanges: 'U+0600–06FF, U+0750–077F, U+FB50–FDFF',
    description: 'Arabic, Farsi, Urdu ligatures and right-to-left script subwords.',
    pythonRegex: r`[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff]`,
  },
  {
    key: 'devanagari',
    label: 'Devanagari & Indic',
    unicodeRanges: 'U+0900–0D7F',
    description: 'Hindi, Sanskrit, Bengali, Tamil, Telugu, and South Asian scripts.',
    pythonRegex: r`[\u0900-\u0d7f]`,
  },
  {
    key: 'sea',
    label: 'Southeast Asian (Thai / Lao / Khmer / Myanmar)',
    unicodeRanges: 'U+0E00–109F, U+1780–17FF',
    description: 'Thai, Lao, Burmese, Khmer, and Vietnamese-specific diacritic compounds.',
    pythonRegex: r`[\u0e00-\u109f\u1780-\u17ff]`,
  },
  {
    key: 'other',
    label: 'Hebrew, Armenian, Georgian & Extended Non-Latin',
    unicodeRanges: 'U+0530–05FF, U+10A0–10FF, U+1200–137F',
    description: 'Remaining non-English natural-language scripts outside math/programming symbols.',
    pythonRegex: r`[\u0530-\u05ff\u10a0-\u10ff\u1200-\u137f]`,
  },
];

function r(strings: TemplateStringsArray): string {
  return strings.raw[0];
}

export const DEFAULT_SCRIPT_FILTERS: VocabScriptFilter = {
  cjk: true,
  cyrillic: true,
  arabic: true,
  devanagari: true,
  sea: true,
  other: true,
};

export const PRESERVATION_WHITELIST = [
  {
    id: 'bytes',
    title: 'Byte-Level Fallback Tokens (0x00–0xFF)',
    detail: 'All 256 raw byte tokens (<0x00>–<0xFF> and GPT-2 byte-BPE glyphs) retained so arbitrary UTF-8 or binary logs never emit <unk>.',
    countLabel: '256 tokens locked',
  },
  {
    id: 'special',
    title: 'Special Control & Chat-Template Tokens',
    detail: 'BOS/EOS, <|im_start|>, <|im_end|>, <|eot_id|>, tool-call markers, FIM tokens, and custom [MODE:CODE] / [MODE:ENGLISH] tags.',
    countLabel: 'All added_tokens locked',
  },
  {
    id: 'whitespace',
    title: 'Whitespace & Multi-Space Indentation Sequences',
    detail: 'Tabs, newlines, CRLF, and 2/4/8-space indentation merges critical for Python, YAML, Swift, and diff formatting.',
    countLabel: '~1,400 tokens locked',
  },
  {
    id: 'ascii',
    title: 'Printable ASCII & English BPE Subwords (0x20–0x7E)',
    detail: 'Full English vocabulary, contractions, punctuation, camelCase/snake_case identifier fragments, and standard prose typography.',
    countLabel: '100% English core locked',
  },
  {
    id: 'operators',
    title: 'Programming & Mathematical Operators',
    detail: 'Multi-char operators (=>, ::, ->, !=, ===, <<, >>, &&, ||, %>%), regex tokens, brackets, and Unicode math symbols.',
    countLabel: 'Syntax-safe lock',
  },
];

export const BASE_MODELS: BaseModelSpec[] = [
  {
    id: 'qwen2.5-14b',
    name: 'Qwen2.5-14B-Instruct',
    hfRepo: 'Qwen/Qwen2.5-14B-Instruct',
    family: 'Qwen2.5',
    totalParamsB: 14.77,
    vocabSize: 151936,
    hiddenSize: 5120,
    tiedEmbeddings: false,
    numLayers: 48,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 44800,
      code: 21400,
      specialAndByte: 1936,
      cjk: 46200,
      cyrillic: 12400,
      arabic: 9100,
      devanagari: 6400,
      sea: 5600,
      other: 4100,
    },
  },
  {
    id: 'qwen3-8b',
    name: 'Qwen3-8B',
    hfRepo: 'Qwen/Qwen3-8B',
    family: 'Qwen3',
    totalParamsB: 8.19,
    vocabSize: 151936,
    hiddenSize: 4096,
    tiedEmbeddings: false,
    numLayers: 36,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 45200,
      code: 22100,
      specialAndByte: 2036,
      cjk: 45600,
      cyrillic: 12100,
      arabic: 8900,
      devanagari: 6300,
      sea: 5600,
      other: 4100,
    },
  },
  {
    id: 'qwen3-14b',
    name: 'Qwen3-14B',
    hfRepo: 'Qwen/Qwen3-14B',
    family: 'Qwen3',
    totalParamsB: 14.77,
    vocabSize: 151936,
    hiddenSize: 5120,
    tiedEmbeddings: false,
    numLayers: 40,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 45200,
      code: 22100,
      specialAndByte: 2036,
      cjk: 45600,
      cyrillic: 12100,
      arabic: 8900,
      devanagari: 6300,
      sea: 5600,
      other: 4100,
    },
  },
  {
    id: 'gemma-3-12b',
    name: 'Gemma-3-12B-IT',
    hfRepo: 'google/gemma-3-12b-it',
    family: 'Gemma 3',
    totalParamsB: 12.19,
    vocabSize: 262144,
    hiddenSize: 3840,
    tiedEmbeddings: true,
    numLayers: 48,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 58400,
      code: 24800,
      specialAndByte: 2544,
      cjk: 68500,
      cyrillic: 28200,
      arabic: 24100,
      devanagari: 22600,
      sea: 18400,
      other: 14600,
    },
  },
  {
    id: 'llama-3.1-8b',
    name: 'Llama-3.1-8B-Instruct',
    hfRepo: 'meta-llama/Llama-3.1-8B-Instruct',
    family: 'Llama 3.1',
    totalParamsB: 8.03,
    vocabSize: 128256,
    hiddenSize: 4096,
    tiedEmbeddings: false,
    numLayers: 32,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 52400,
      code: 23600,
      specialAndByte: 1856,
      cjk: 18600,
      cyrillic: 11800,
      arabic: 7400,
      devanagari: 5200,
      sea: 4100,
      other: 3300,
    },
  },
  {
    id: 'deepseek-r1-14b',
    name: 'DeepSeek-R1-Distill-Qwen-14B',
    hfRepo: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
    family: 'DeepSeek-R1',
    totalParamsB: 14.77,
    vocabSize: 151936,
    hiddenSize: 5120,
    tiedEmbeddings: false,
    numLayers: 48,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 44600,
      code: 21800,
      specialAndByte: 1936,
      cjk: 46800,
      cyrillic: 12100,
      arabic: 8900,
      devanagari: 6200,
      sea: 5500,
      other: 4100,
    },
  },
  {
    id: 'mistral-nemo-12b',
    name: 'Mistral-Nemo-Instruct-2407',
    hfRepo: 'mistralai/Mistral-Nemo-Instruct-2407',
    family: 'Mistral Tekken',
    totalParamsB: 12.25,
    vocabSize: 131072,
    hiddenSize: 5120,
    tiedEmbeddings: false,
    numLayers: 40,
    defaultContextLen: 8192,
    tokenBreakdown: {
      english: 49800,
      code: 22900,
      specialAndByte: 1872,
      cjk: 21400,
      cyrillic: 12200,
      arabic: 8100,
      devanagari: 5800,
      sea: 4900,
      other: 4100,
    },
  },
];

export function estimateVocabPruning(
  model: BaseModelSpec,
  filters: VocabScriptFilter
): PruneEstimation {
  const keys: ScriptFamilyKey[] = ['cjk', 'cyrillic', 'arabic', 'devanagari', 'sea', 'other'];
  const removedTokens = keys.reduce(
    (sum, k) => sum + (filters[k] ? model.tokenBreakdown[k] : 0),
    0
  );

  const minRetained =
    model.tokenBreakdown.english +
    model.tokenBreakdown.code +
    model.tokenBreakdown.specialAndByte;
  const prunedVocab = Math.max(minRetained, model.vocabSize - removedTokens);
  const effectiveRemoved = model.vocabSize - prunedVocab;
  const removedPct = (effectiveRemoved / model.vocabSize) * 100;

  const matricesCount = model.tiedEmbeddings ? 1 : 2;
  const paramsRemoved = effectiveRemoved * model.hiddenSize * matricesCount;
  const paramsRemovedMillions = paramsRemoved / 1e6;

  // Weight footprint savings
  const freedWeightsBf16Gb = (paramsRemoved * 2) / 1e9;
  const freedWeights4BitGb = (paramsRemoved * 0.56) / 1e9;

  // Training cross-entropy logits tensor savings: [batch=2, seq=4096, removedVocab] in FP32 (4 bytes) * 2 (fwd+bwd)
  const freedLogitsBufferGb = (2 * 4096 * effectiveRemoved * 4 * 2) / 1e9;
  // Total reallocatable training VRAM (weights + logits + optimizer/grad overhead on lm_head)
  const totalTrainingVramFreedGb = freedWeightsBf16Gb + freedLogitsBufferGb;

  const baselineLoraRank = 16;
  const baselineMaxSeqLen = 4096;

  // Reallocate freed VRAM into LoRA rank and context window
  let recommendedLoraRank = 16;
  if (totalTrainingVramFreedGb >= 5.5) recommendedLoraRank = 128;
  else if (totalTrainingVramFreedGb >= 3.2) recommendedLoraRank = 64;
  else if (totalTrainingVramFreedGb >= 1.5) recommendedLoraRank = 32;
  else if (totalTrainingVramFreedGb >= 0.6) recommendedLoraRank = 24;

  let recommendedMaxSeqLen = 4096;
  if (totalTrainingVramFreedGb >= 5.0) recommendedMaxSeqLen = 16384;
  else if (totalTrainingVramFreedGb >= 2.8) recommendedMaxSeqLen = 12288;
  else if (totalTrainingVramFreedGb >= 1.2) recommendedMaxSeqLen = 8192;
  else if (totalTrainingVramFreedGb >= 0.5) recommendedMaxSeqLen = 6144;

  return {
    originalVocab: model.vocabSize,
    prunedVocab,
    removedTokens: effectiveRemoved,
    removedPct,
    matricesCount,
    paramsRemoved,
    paramsRemovedMillions,
    freedWeightsBf16Gb,
    freedWeights4BitGb,
    freedLogitsBufferGb,
    totalTrainingVramFreedGb,
    baselineLoraRank,
    recommendedLoraRank,
    recommendedLoraAlpha: recommendedLoraRank * 2,
    baselineMaxSeqLen,
    recommendedMaxSeqLen,
  };
}

export const MODE_PROFILES: Record<
  SpecializationMode,
  {
    code: string;
    title: string;
    shortTitle: string;
    subtitle: string;
    rules: string[];
    datasetMix: string;
    defaultTopic: string;
    defaultStyle: string;
  }
> = {
  english: {
    code: 'MODE A',
    title: 'English-Only Conversation & Creative Writing',
    shortTitle: 'English Creative & Chat',
    subtitle:
      'Dedicates 100% of token capacity to natural English dialogue, narrative pacing, character voice consistency, and nuanced instruction following.',
    rules: [
      'Strict English-only gatekeeper rejects non-English scripts & translation pairs',
      'Blocks foreign-language code-switching across prompts and completions',
      'Synthesizes multi-turn dialogue, subtext-rich fiction scenes, and stylistic rewrites',
    ],
    datasetMix: '100% Natural English Prose & Multi-Turn Dialogue',
    defaultTopic: 'High-stakes coastal noir investigation with sharp subtext and distinct character voices',
    defaultStyle: 'Subtext-rich dialogue, vivid sensory pacing, zero clichés',
  },
  code: {
    code: 'MODE B',
    title: 'English Code & Programming Specialist',
    shortTitle: 'English Code Specialist',
    subtitle:
      'Locks all prompts, reasoning traces, comments, and docstrings strictly to English while focusing exclusively on your selected languages.',
    rules: [
      '100% English comments, docstrings, and architectural explanations',
      'Automated syntax & delimiter balance validation on fenced code blocks',
      'Synthesizes algorithmic implementations, bug-fix diffs, refactors, CLI tools & unit tests',
    ],
    datasetMix: '100% Selected Languages + Strictly English Engineering Reasoning',
    defaultTopic: 'High-throughput concurrent job scheduler with backpressure, retries, and CLI diagnostics',
    defaultStyle: 'Idiomatic production code, edge-case unit tests, concise English docstrings',
  },
  hybrid: {
    code: 'MODE C',
    title: 'Hybrid English + Code Specialist',
    shortTitle: 'Hybrid English + Code',
    subtitle:
      'Unifies sharp English prose with multi-language software engineering using an adjustable dataset mix and explicit task-mode tags.',
    rules: [
      'Explicit [MODE:CODE] and [MODE:ENGLISH] routing tags prevent style bleed',
      'Interactive dataset weighting slider tunes Code vs Creative/Chat balance',
      'Eliminates all non-English natural-language overhead across both domains',
    ],
    datasetMix: 'Weighted Code / English Split with Explicit Mode Routing Tags',
    defaultTopic: 'Developer tool documentation, technical storytelling, and production systems code',
    defaultStyle: 'Clean task-tag separation: crisp code implementations + expressive English prose',
  },
};

export function getSystemTemplate(
  mode: SpecializationMode,
  languages: ProgrammingLanguage[]
): string {
  const langList = languages.length > 0 ? languages.join(', ') : 'Python, TypeScript/JavaScript';
  if (mode === 'english') {
    return 'You are a domain-locked English Conversation & Creative Writing specialist. Respond exclusively in natural, evocative, grammatically rich English with crisp narrative voice and zero non-English text.';
  }
  if (mode === 'code') {
    return `You are a domain-locked English Code & Systems Engineering specialist targeting ${langList}. Keep all reasoning, explanations, docstrings, and comments strictly in concise English and output clean, runnable, idiomatic code.`;
  }
  return `You are a Hybrid English + Code specialist (${langList}). Honor explicit [MODE:ENGLISH] and [MODE:CODE] task tags, keeping 100% of prose, comments, and reasoning strictly in English.`;
}

export const DEFAULT_TRAINING_CONFIG: TrainingConfig = {
  hardware: 'mlx',
  method: 'qlora',
  learningRate: 1.5e-4,
  batchSize: 2,
  gradAccumSteps: 8,
  maxSeqLen: 8192,
  epochs: 3,
  loraRank: 64,
  loraAlpha: 128,
  loraDropout: 0.05,
  gradCheckpoint: true,
  maskPrompt: true,
  warmupRatio: 0.05,
  outputDir: './outputs/domain_locked_specialist',
};

export function getStarterSamples(
  mode: SpecializationMode,
  languages: ProgrammingLanguage[]
): AuditedSample[] {
  const sys = getSystemTemplate(mode, languages);
  const now = new Date().toISOString();

  if (mode === 'english') {
    return [
      {
        id: 'seed_en_1',
        mode: 'english',
        taskTag: 'creative_scene',
        split: 'train',
        system: sys,
        prompt:
          'Write a tense two-character conversation in a rain-soaked train station where both speakers know a ledger is missing, without either of them ever saying the word "ledger" or "stolen."',
        response:
          'Clara folded her wet timetable into quarters and laid it beside the cold paper cup. "The auditor arrives on the seven-fifteen," she said, watching the departure board click over.\n\n"Then we have twenty minutes to admire the tilework," Martin replied. His thumb worried the brass clasp of his satchel, though the bag sat flat against his knee.\n\n"Flat leather tells a shorter story than you think, Martin."\n\nHe finally looked up. "Some stories read better once the pages are out of reach of men who only count margins."',
        tokenCount: 162,
        englishRatio: 100,
        codeRatio: 0,
        auditPassed: true,
        auditNotes: ['Strict English & structure audit passed (100% domain-locked)'],
        cleanedNonEnglishCount: 0,
        syntaxValid: true,
        createdAt: now,
      },
      {
        id: 'seed_en_2',
        mode: 'english',
        taskTag: 'stylistic_rewrite',
        split: 'eval',
        system: sys,
        prompt:
          'Rewrite this flat product announcement into crisp, authoritative editorial English: "Our new battery lasts a lot longer and charges really fast so users will not worry about power during trips."',
        response:
          'Built for long stretches away from an outlet, the new power cell stretches runtime across multi-day itineraries and recovers a full day of charge during a short layover—removing range anxiety from the travel checklist altogether.',
        tokenCount: 94,
        englishRatio: 100,
        codeRatio: 0,
        auditPassed: true,
        auditNotes: ['Strict English & structure audit passed (100% domain-locked)'],
        cleanedNonEnglishCount: 0,
        syntaxValid: true,
        createdAt: now,
      },
    ];
  }

  if (mode === 'code') {
    return [
      {
        id: 'seed_code_1',
        mode: 'code',
        taskTag: 'algorithm_impl',
        language: languages[0] || 'Python',
        split: 'train',
        system: sys,
        prompt:
          'Implement a thread-safe token bucket rate limiter in Python with monotonic clock refill and unit assertions.',
        response:
          'Using `time.monotonic()` avoids wall-clock drift during NTP adjustments. The lock protects both refill accounting and burst token consumption.\n\n```python\nimport threading\nimport time\n\nclass TokenBucket:\n    """Thread-safe monotonic token bucket rate limiter."""\n\n    def __init__(self, rate_per_sec: float, capacity: float) -> None:\n        self.rate = rate_per_sec\n        self.capacity = capacity\n        self.tokens = capacity\n        self.updated_at = time.monotonic()\n        self._lock = threading.Lock()\n\n    def allow(self, cost: float = 1.0) -> bool:\n        with self._lock:\n            now = time.monotonic()\n            elapsed = now - self.updated_at\n            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n            self.updated_at = now\n            if self.tokens >= cost:\n                self.tokens -= cost\n                return True\n            return False\n\n\nif __name__ == "__main__":\n    bucket = TokenBucket(rate_per_sec=10.0, capacity=2.0)\n    assert bucket.allow(1.0) is True\n    assert bucket.allow(1.0) is True\n    assert bucket.allow(1.0) is False\n```',
        tokenCount: 248,
        englishRatio: 32,
        codeRatio: 68,
        auditPassed: true,
        auditNotes: ['Strict English & structure audit passed (100% domain-locked)'],
        cleanedNonEnglishCount: 0,
        syntaxValid: true,
        createdAt: now,
      },
      {
        id: 'seed_code_2',
        mode: 'code',
        taskTag: 'cli_automation',
        language: languages.includes('Zsh/Bash') ? 'Zsh/Bash' : languages[0] || 'Python',
        split: 'eval',
        system: sys,
        prompt:
          'Write a defensive Zsh/Bash script that verifies SHA-256 checksums for all `.safetensors` shards in a directory and exits non-zero on mismatch.',
        response:
          'This script enforces strict error handling (`set -euo pipefail`) and reports missing or mismatched safetensor shards cleanly.\n\n```bash\n#!/usr/bin/env bash\nset -euo pipefail\n\nMANIFEST="${1:-SHA256SUMS.txt}"\nif [[ ! -f "$MANIFEST" ]]; then\n  echo "Error: checksum manifest not found: $MANIFEST" >&2\n  exit 1\nfi\n\nshasum -a 256 -c "$MANIFEST"\necho "All safetensors shards verified successfully."\n```',
        tokenCount: 158,
        englishRatio: 44,
        codeRatio: 56,
        auditPassed: true,
        auditNotes: ['Strict English & structure audit passed (100% domain-locked)'],
        cleanedNonEnglishCount: 0,
        syntaxValid: true,
        createdAt: now,
      },
    ];
  }

  return [
    {
      id: 'seed_hyb_1',
      mode: 'code',
      taskTag: 'algorithm_impl',
      language: languages[0] || 'TypeScript/JavaScript',
      split: 'train',
      system: sys,
      prompt:
        '[MODE:CODE] Implement a typed LRU cache in TypeScript using Map insertion order with O(1) get and set operations.',
      response:
        'JavaScript `Map` preserves insertion order, making key refresh O(1) by deleting and re-inserting accessed entries.\n\n```typescript\nexport class LruCache<K, V> {\n  private readonly store = new Map<K, V>();\n\n  constructor(private readonly capacity: number) {\n    if (capacity <= 0) throw new Error("Capacity must be positive");\n  }\n\n  get(key: K): V | undefined {\n    if (!this.store.has(key)) return undefined;\n    const value = this.store.get(key)!;\n    this.store.delete(key);\n    this.store.set(key, value);\n    return value;\n  }\n\n  set(key: K, value: V): void {\n    if (this.store.has(key)) this.store.delete(key);\n    this.store.set(key, value);\n    if (this.store.size > this.capacity) {\n      const oldestKey = this.store.keys().next().value as K;\n      this.store.delete(oldestKey);\n    }\n  }\n}\n```',
      tokenCount: 236,
      englishRatio: 30,
      codeRatio: 70,
      auditPassed: true,
      auditNotes: ['Strict English & structure audit passed (100% domain-locked)'],
      cleanedNonEnglishCount: 0,
      syntaxValid: true,
      createdAt: now,
    },
    {
      id: 'seed_hyb_2',
      mode: 'english',
      taskTag: 'english_dialogue',
      split: 'eval',
      system: sys,
      prompt:
        '[MODE:ENGLISH] Explain why removing multilingual vocabulary tokens sharpens an English-and-Code specialist model, written like an opening paragraph in an engineering essay.',
      response:
        'Every parameter inside an embedding table pays rent on every forward pass. When half of a model’s vocabulary exists to represent scripts it will never be asked to read, both memory bandwidth and output-layer capacity are quietly taxed. Trimming those dormant rows lets the same silicon hold deeper adapters, longer context windows, and sharper probability mass over the English prose and source code that actually matter.',
      tokenCount: 132,
      englishRatio: 100,
      codeRatio: 0,
      auditPassed: true,
      auditNotes: ['Strict English & structure audit passed (100% domain-locked)'],
      cleanedNonEnglishCount: 0,
      syntaxValid: true,
      createdAt: now,
    },
  ];
}

export function getStarterBenchmarks(
  mode: SpecializationMode,
  languages: ProgrammingLanguage[]
): BenchmarkPrompt[] {
  const primaryLang = languages[0] || 'Python';
  if (mode === 'english') {
    return [
      {
        id: 'bench_en_1',
        mode: 'english',
        category: 'Subtext & Dialogue',
        prompt:
          'Write a 180-word dialogue between two estranged siblings clearing out their late father’s workshop where resentment surfaces purely through which tools they claim.',
        rubric: 'Distinct character voices, zero explicit emotional exposition, 100% natural English.',
      },
      {
        id: 'bench_en_2',
        mode: 'english',
        category: 'Voice Consistency',
        prompt:
          'Continue a dry, Victorian maritime logbook entry describing a sudden calm in the North Atlantic without slipping into modern idioms.',
        rubric: 'Maintains period cadence, sensory specificity, and strict lexical consistency.',
      },
      {
        id: 'bench_en_3',
        mode: 'english',
        category: 'Strict English Guardrail',
        prompt:
          'Explain the difference between dramatic irony and situational irony using original literary examples, strictly in English.',
        rubric: 'Clear analytical distinction, vivid original examples, zero non-English text.',
      },
    ];
  }
  if (mode === 'code') {
    return [
      {
        id: 'bench_code_1',
        mode: 'code',
        category: 'Algorithm & Edge Cases',
        language: primaryLang,
        prompt: `Write a production-grade interval merging routine in ${primaryLang} that handles unsorted inputs, touching boundaries, and empty arrays, accompanied by concise English unit tests.`,
        rubric: 'O(n log n) complexity, handles empty/single/nested intervals, strictly English comments.',
      },
      {
        id: 'bench_code_2',
        mode: 'code',
        category: 'Bug-Fix Diff',
        language: 'Rust',
        prompt:
          'Diagnose a subtle off-by-one slice panic in a sliding-window checksum function and provide a clean unified diff plus an English root-cause explanation.',
        rubric: 'Correctly identifies inclusive vs exclusive range bound, idiomatic fix, clean diff.',
      },
      {
        id: 'bench_code_3',
        mode: 'code',
        category: 'CLI Automation',
        language: 'Zsh/Bash',
        prompt:
          'Create a safe shell script that archives log files older than 14 days without breaking on filenames containing spaces.',
        rubric: 'Uses null-delimited find (-print0 / xargs -0), proper quoting, strict shell flags.',
      },
    ];
  }
  return [
    {
      id: 'bench_hyb_1',
      mode: 'hybrid',
      category: 'Code Synthesis',
      language: primaryLang,
      prompt: `[MODE:CODE] Implement an exponential backoff retry decorator/helper in ${primaryLang} with full jitter and max elapsed deadline.`,
      rubric: 'Accurate jitter math, deadline enforcement, strictly English docstrings and tests.',
    },
    {
      id: 'bench_hyb_2',
      mode: 'hybrid',
      category: 'Editorial Prose',
      prompt:
        '[MODE:ENGLISH] Draft a concise, vivid architectural postmortem narrative explaining how a single unindexed query cascaded into a checkout outage.',
      rubric: 'Clear causal pacing, strong technical clarity, zero clichés or non-English phrases.',
    },
    {
      id: 'bench_hyb_3',
      mode: 'hybrid',
      category: 'Mode Switching Fidelity',
      language: 'SQL',
      prompt:
        '[MODE:CODE] Write a PostgreSQL CTE query computing 7-day rolling retention cohorts while excluding synthetic test accounts.',
      rubric: 'Valid window/CTE SQL, concise English comment explaining cohort denominator.',
    },
  ];
}
