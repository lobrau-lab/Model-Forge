import { GoogleGenAI } from '@google/genai';

const GEMINI_MODEL = 'gemini-4-hydrogen';

export type SpecializationMode = 'english' | 'code' | 'hybrid';

export interface SynthesizeRequest {
  mode: SpecializationMode;
  topic: string;
  style: string;
  sampleCount: number;
  languages: string[];
  hybridCodeWeight: number;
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

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Add your key in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

// Non-English script ranges (CJK, Hangul, Hiragana/Katakana, Cyrillic, Arabic, Devanagari, Hebrew, Thai, Greek, etc.)
const NON_ENGLISH_SCRIPT_REGEX =
  /[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u0900-\u097F\u0E00-\u0E7F\u1100-\u11FF\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]/g;

// Common foreign-language translation or code-switching phrases (strict Mode A/B/C rejection)
const TRANSLATION_LEAK_REGEX =
  /\b(translate\s+into\s+(spanish|french|german|chinese|japanese|korean|russian|arabic|hindi)|en\s+español|en\s+français|auf\s+deutsch)\b/i;

function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 3.8));
}

function splitCodeAndProse(text: string): { proseParts: string[]; codeParts: string[] } {
  const proseParts: string[] = [];
  const codeParts: string[] = [];
  const fenceRegex = /```[\w+-]*\n[\s\S]*?```/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;

  while ((match = fenceRegex.exec(text)) !== null) {
    if (match.index > lastIdx) {
      proseParts.push(text.slice(lastIdx, match.index));
    }
    codeParts.push(match[0]);
    lastIdx = match.index + match[0].length;
  }
  if (lastIdx < text.length) {
    proseParts.push(text.slice(lastIdx));
  }
  return { proseParts, codeParts };
}

function checkCodeSyntaxBalance(codeParts: string[]): { valid: boolean; reason?: string } {
  if (codeParts.length === 0) return { valid: true };
  for (const block of codeParts) {
    const body = block.replace(/^```[\w+-]*\n?/, '').replace(/```$/, '');
    let parens = 0;
    let braces = 0;
    let brackets = 0;
    let inSingle = false;
    let inDouble = false;
    let escaped = false;

    for (let i = 0; i < body.length; i++) {
      const ch = body[i];
      if (escaped) {
        escaped = false;
        continue;
      }
      if (ch === '\\') {
        escaped = true;
        continue;
      }
      if (ch === "'" && !inDouble) {
        inSingle = !inSingle;
        continue;
      }
      if (ch === '"' && !inSingle) {
        inDouble = !inDouble;
        continue;
      }
      if (inSingle || inDouble) continue;

      if (ch === '(') parens++;
      else if (ch === ')') parens--;
      else if (ch === '{') braces++;
      else if (ch === '}') braces--;
      else if (ch === '[') brackets++;
      else if (ch === ']') brackets--;

      if (parens < -1 || braces < -1 || brackets < -1) {
        return { valid: false, reason: 'Unbalanced closing delimiter in code block' };
      }
    }

    if (Math.abs(parens) > 0 || Math.abs(braces) > 0 || Math.abs(brackets) > 0) {
      return { valid: false, reason: 'Unclosed parentheses, braces, or brackets in code block' };
    }
  }
  return { valid: true };
}

/**
 * Automated Strict-English Gatekeeper:
 * Strips non-English natural-language characters outside code blocks, flags translation leaks,
 * validates balanced code syntax in Mode B/C, and computes exact English-vs-Code ratios.
 */
export function runStrictEnglishAudit(raw: {
  id?: string;
  mode: SpecializationMode;
  taskTag: string;
  language?: string;
  system: string;
  prompt: string;
  response: string;
  split?: 'train' | 'eval';
}): AuditedSample {
  const auditNotes: string[] = [];
  let cleanedCount = 0;

  const cleanTextPreservingCode = (input: string): string => {
    const fenceRegex = /(```[\w+-]*\n[\s\S]*?```)/g;
    const segments = input.split(fenceRegex);
    return segments
      .map((seg) => {
        if (seg.startsWith('```')) {
          // Inside code blocks: check non-English in comments/strings, flag if found
          const matches = seg.match(NON_ENGLISH_SCRIPT_REGEX);
          if (matches && matches.length > 0) {
            cleanedCount += matches.length;
            return seg.replace(NON_ENGLISH_SCRIPT_REGEX, '');
          }
          return seg;
        }
        const matches = seg.match(NON_ENGLISH_SCRIPT_REGEX);
        if (matches && matches.length > 0) {
          cleanedCount += matches.length;
          return seg.replace(NON_ENGLISH_SCRIPT_REGEX, '');
        }
        return seg;
      })
      .join('');
  };

  const cleanedPrompt = cleanTextPreservingCode(raw.prompt).trim();
  const cleanedResponse = cleanTextPreservingCode(raw.response).trim();

  if (cleanedCount > 0) {
    auditNotes.push(`Stripped ${cleanedCount} non-English script character(s)`);
  }

  const combined = `${cleanedPrompt}\n${cleanedResponse}`;
  const hasTranslationLeak = TRANSLATION_LEAK_REGEX.test(combined);
  if (hasTranslationLeak) {
    auditNotes.push('Rejected foreign-language translation or code-switching pattern');
  }

  const { proseParts, codeParts } = splitCodeAndProse(cleanedResponse);
  const proseLen = proseParts.join('').trim().length + cleanedPrompt.length;
  const codeLen = codeParts.join('').trim().length;
  const totalLen = Math.max(1, proseLen + codeLen);
  const codeRatio = Math.round((codeLen / totalLen) * 100);
  const englishRatio = 100 - codeRatio;

  const syntaxCheck = checkCodeSyntaxBalance(codeParts);
  if (!syntaxCheck.valid && syntaxCheck.reason) {
    auditNotes.push(syntaxCheck.reason);
  }

  if (raw.mode === 'code' && codeParts.length === 0) {
    auditNotes.push('Mode B expects fenced code implementation block');
  }
  if (raw.mode === 'english' && codeParts.length > 0) {
    auditNotes.push('Mode A English Specialist prefers pure prose without fenced code blocks');
  }

  const tooShort = cleanedPrompt.length < 12 || cleanedResponse.length < 24;
  if (tooShort) {
    auditNotes.push('Sample too short for training quality threshold');
  }

  const auditPassed =
    !hasTranslationLeak &&
    !tooShort &&
    cleanedCount <= 4 &&
    syntaxCheck.valid &&
    (raw.mode !== 'code' || codeParts.length > 0);

  if (auditPassed && auditNotes.length === 0) {
    auditNotes.push('Strict English & structure audit passed (100% domain-locked)');
  }

  return {
    id: raw.id || `smp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`,
    mode: raw.mode,
    taskTag: raw.taskTag,
    language: raw.language,
    split: raw.split || 'train',
    system: raw.system,
    prompt: cleanedPrompt,
    response: cleanedResponse,
    tokenCount: estimateTokens(raw.system + cleanedPrompt + cleanedResponse),
    englishRatio,
    codeRatio,
    auditPassed,
    auditNotes,
    cleanedNonEnglishCount: cleanedCount,
    syntaxValid: syntaxCheck.valid,
    createdAt: new Date().toISOString(),
  };
}

function getSystemTemplate(mode: SpecializationMode, languages: string[]): string {
  if (mode === 'english') {
    return 'You are a domain-locked English Conversation & Creative Writing specialist. Respond exclusively in natural, evocative, grammatically rich English with crisp narrative voice and zero non-English text.';
  }
  if (mode === 'code') {
    return `You are a domain-locked English Code & Systems Engineering specialist targeting ${languages.join(', ')}. Keep all reasoning, explanations, docstrings, and comments strictly in concise English and output clean, runnable, idiomatic code.`;
  }
  return `You are a Hybrid English + Code specialist (${languages.join(', ')}). Honor explicit [MODE:ENGLISH] and [MODE:CODE] task tags, keeping 100% of prose, comments, and reasoning strictly in English.`;
}

async function callGeminiJsonWithRetry<T>(
  systemInstruction: string,
  userPrompt: string,
  schema: Record<string, unknown>,
  retries = 2
): Promise<T> {
  const ai = getAiClient();
  let lastError: unknown;

  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const interaction = await ai.interactions.create({
        model: GEMINI_MODEL,
        input: userPrompt,
        system_instruction: systemInstruction,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema,
        },
      });

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        throw new Error('Gemini returned an empty response payload.');
      }
      return JSON.parse(rawText) as T;
    } catch (err) {
      lastError = err;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 600 * (attempt + 1)));
      }
    }
  }
  throw lastError;
}

export async function synthesizeDatasetSamples(req: SynthesizeRequest): Promise<AuditedSample[]> {
  const langs = req.languages.length > 0 ? req.languages : ['Python', 'TypeScript/JavaScript'];
  const systemTemplate = getSystemTemplate(req.mode, langs);

  let modeDirective = '';
  if (req.mode === 'english') {
    modeDirective = `Generate ${req.sampleCount} distinct, high-craft English-only training pairs covering multi-turn conversational exchanges, creative fiction scenes, subtext-rich dialogue, and stylistic rewrites.
STRICT RULE: 100% English prose only. Zero non-English characters, zero translation tasks, zero code blocks.
Theme/Seed: "${req.topic}". Desired style/focus: "${req.style}".
Set taskTag to one of: "english_dialogue", "creative_scene", "stylistic_rewrite", "nuanced_instruction".`;
  } else if (req.mode === 'code') {
    modeDirective = `Generate ${req.sampleCount} distinct, high-craft English + Code training pairs targeting these languages: ${langs.join(', ')}.
Cover algorithmic implementations, bug-fix diffs, architectural refactors, CLI automation scripts, and unit-tested functions.
STRICT RULE: All prompts, explanations, comments, and docstrings MUST be strictly in English. Every response MUST contain a clean, syntactically valid fenced code block (\`\`\`lang ... \`\`\`).
Theme/Seed: "${req.topic}". Desired task focus: "${req.style}".
Set taskTag to one of: "algorithm_impl", "bugfix_diff", "arch_refactor", "cli_automation", "unit_tested_fn" and set "language" to the primary language used.`;
  } else {
    const codeCount = Math.max(
      1,
      Math.min(req.sampleCount - 1, Math.round((req.sampleCount * req.hybridCodeWeight) / 100))
    );
    const englishCount = Math.max(1, req.sampleCount - codeCount);
    modeDirective = `Generate ${req.sampleCount} distinct Hybrid English + Code training pairs:
- Exactly ${codeCount} coding samples prefixed with "[MODE:CODE]" in the prompt targeting ${langs.join(', ')} (with fenced code blocks and strictly English docstrings/comments).
- Exactly ${englishCount} English conversation or creative writing samples prefixed with "[MODE:ENGLISH]" in the prompt (pure rich English prose, no code blocks).
STRICT RULE: Zero non-English natural language anywhere.
Theme/Seed: "${req.topic}". Focus: "${req.style}".`;
  }

  const schema = {
    type: 'object',
    properties: {
      samples: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            taskTag: { type: 'string' },
            language: { type: 'string' },
            prompt: { type: 'string' },
            response: { type: 'string' },
          },
          required: ['taskTag', 'prompt', 'response'],
        },
      },
    },
    required: ['samples'],
  };

  const result = await callGeminiJsonWithRetry<{
    samples: Array<{ taskTag: string; language?: string; prompt: string; response: string }>;
  }>(
    'You are an expert LLM dataset curation engineer producing sharp, domain-locked English-only and Code fine-tuning data. Output valid JSON strictly matching the requested schema.',
    modeDirective,
    schema
  );

  const items = Array.isArray(result.samples) ? result.samples : [];
  return items.map((item, idx) => {
    // 80/20 train/eval split (ensure at least 1 eval when >= 4 samples)
    const isEval = items.length >= 4 && (idx + 1) % 5 === 0;
    const isCodeSample =
      req.mode === 'code' || (req.mode === 'hybrid' && item.prompt.includes('[MODE:CODE]'));
    return runStrictEnglishAudit({
      mode: req.mode === 'hybrid' ? (isCodeSample ? 'code' : 'english') : req.mode,
      taskTag: item.taskTag || (isCodeSample ? 'code_task' : 'english_prose'),
      language: item.language || (isCodeSample ? langs[idx % langs.length] : undefined),
      system: systemTemplate,
      prompt: item.prompt,
      response: item.response,
      split: isEval ? 'eval' : 'train',
    });
  });
}

export async function generateDomainBenchmarks(req: {
  mode: SpecializationMode;
  topic: string;
  languages: string[];
}): Promise<BenchmarkPrompt[]> {
  const langs = req.languages.length > 0 ? req.languages : ['Python', 'TypeScript/JavaScript'];
  const schema = {
    type: 'object',
    properties: {
      benchmarks: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            category: { type: 'string' },
            language: { type: 'string' },
            prompt: { type: 'string' },
            rubric: { type: 'string' },
          },
          required: ['category', 'prompt', 'rubric'],
        },
      },
    },
    required: ['benchmarks'],
  };

  const userPrompt =
    req.mode === 'english'
      ? `Generate 6 rigorous English-only evaluation benchmark prompts for a Creative Writing & Conversation specialist focused on "${req.topic}". Include dialogue subtext, voice consistency, narrative pacing, and strict English-only constraint tests. Provide a concise grading rubric for each.`
      : req.mode === 'code'
        ? `Generate 6 rigorous English-Code evaluation benchmark prompts targeting ${langs.join(', ')} around "${req.topic}". Include edge-case algorithm synthesis, debugging diffs, refactoring, and unit test verification. Provide a concise grading rubric for each.`
        : `Generate 6 Hybrid English + Code evaluation prompts (${langs.join(', ')}) around "${req.topic}": 3 prefixed with [MODE:CODE] and 3 prefixed with [MODE:ENGLISH]. Provide a concise grading rubric for each.`;

  const result = await callGeminiJsonWithRetry<{
    benchmarks: Array<{ category: string; language?: string; prompt: string; rubric: string }>;
  }>(
    'You design domain-locked LLM evaluation suites in strict English. Return JSON matching the schema.',
    userPrompt,
    schema
  );

  return (result.benchmarks || []).map((b, i) => ({
    id: `bench_${Date.now().toString(36)}_${i + 1}`,
    mode: req.mode,
    category: b.category,
    language: b.language,
    prompt: b.prompt.replace(NON_ENGLISH_SCRIPT_REGEX, '').trim(),
    rubric: b.rubric.replace(NON_ENGLISH_SCRIPT_REGEX, '').trim(),
  }));
}
