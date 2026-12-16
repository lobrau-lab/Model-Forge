import { InferenceServerConfig, ServerProviderType } from './types';

export interface ProviderPreset {
  id: ServerProviderType;
  label: string;
  defaultUrl: string;
  defaultTeacher: string;
  corsHint: string;
}

export const SERVER_PROVIDER_PRESETS: Record<ServerProviderType, ProviderPreset> = {
  'mlx-lm': {
    id: 'mlx-lm',
    label: 'Apple MLX-LM Server (M5 Native)',
    defaultUrl: 'http://localhost:8080/v1',
    defaultTeacher: 'mlx-community/Qwen3-32B-4bit',
    corsHint: 'Run: mlx_lm.server --model mlx-community/Qwen3-32B-4bit --port 8080',
  },
  'llama-cpp': {
    id: 'llama-cpp',
    label: 'llama.cpp (llama-server)',
    defaultUrl: 'http://localhost:8080/v1',
    defaultTeacher: 'qwen3.5-teacher.gguf',
    corsHint: 'Run: llama-server -m teacher.gguf --port 8080 --host 0.0.0.0',
  },
  ollama: {
    id: 'ollama',
    label: 'Ollama Local Server',
    defaultUrl: 'http://localhost:11434/v1',
    defaultTeacher: 'qwen2.5:32b',
    corsHint: 'Run with CORS enabled: OLLAMA_ORIGINS="*" ollama serve',
  },
  'lm-studio': {
    id: 'lm-studio',
    label: 'LM Studio Server',
    defaultUrl: 'http://localhost:1234/v1',
    defaultTeacher: 'qwen2.5-32b-instruct',
    corsHint: 'Enable "CORS" inside LM Studio -> Developer -> Local Server Settings.',
  },
  vllm: {
    id: 'vllm',
    label: 'vLLM / SGLang Engine',
    defaultUrl: 'http://localhost:8000/v1',
    defaultTeacher: 'Qwen/Qwen3-32B',
    corsHint: 'Start vLLM with: --allowed-origins "*"',
  },
  'openai-compat': {
    id: 'openai-compat',
    label: 'Universal OpenAI-Compatible API',
    defaultUrl: 'https://api.openai.com/v1',
    defaultTeacher: 'gpt-4o',
    corsHint: 'Any endpoint implementing /v1/models and /v1/chat/completions.',
  },
};

export interface ServerConnectionResult {
  connected: boolean;
  models: string[];
  latencyMs: number;
  error?: string;
}

function normalizeBaseUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, '');
}

function buildHeaders(apiKey: string): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (apiKey.trim()) {
    headers['Authorization'] = `Bearer ${apiKey.trim()}`;
  }
  return headers;
}

/**
 * Tests connectivity against a Universal Inference Server and lists available models.
 */
export async function discoverServerModels(
  config: InferenceServerConfig
): Promise<ServerConnectionResult> {
  const base = normalizeBaseUrl(config.baseUrl);
  const start = performance.now();

  try {
    const res = await fetch(`${base}/models`, {
      method: 'GET',
      headers: buildHeaders(config.apiKey),
    });

    if (res.ok) {
      const json = await res.json();
      const list: string[] = Array.isArray(json?.data)
        ? json.data.map((m: { id?: string }) => m.id).filter(Boolean)
        : Array.isArray(json?.models)
          ? json.models.map((m: { name?: string; id?: string }) => m.name || m.id).filter(Boolean)
          : [];

      return {
        connected: true,
        models: list,
        latencyMs: Math.round(performance.now() - start),
      };
    }

    // Fallback for Ollama native endpoint if /v1/models returned 404
    if (config.provider === 'ollama') {
      const ollamaRoot = base.replace(/\/v1$/, '');
      const alt = await fetch(`${ollamaRoot}/api/tags`);
      if (alt.ok) {
        const json = await alt.json();
        const list = Array.isArray(json?.models)
          ? json.models.map((m: { name?: string }) => m.name).filter(Boolean)
          : [];
        return {
          connected: true,
          models: list,
          latencyMs: Math.round(performance.now() - start),
        };
      }
    }

    return {
      connected: false,
      models: [],
      latencyMs: Math.round(performance.now() - start),
      error: `Server responded with HTTP ${res.status} (${res.statusText}).`,
    };
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : 'Network error';
    return {
      connected: false,
      models: [],
      latencyMs: Math.round(performance.now() - start),
      error: `Could not reach ${base}/models (${rawMsg}). Check that the server is running and allows browser CORS.`,
    };
  }
}

export interface TeacherCompletionResult {
  content: string;
  reasoningTrace?: string;
  tokensGenerated: number;
  latencyMs: number;
  topLogprobsCaptured: boolean;
}

function extractThinking(raw: string): { content: string; reasoningTrace?: string } {
  const match = raw.match(/<think>([\s\S]*?)<\/think>([\s\S]*)/i);
  if (match) {
    return {
      reasoningTrace: match[1].trim(),
      content: match[2].trim(),
    };
  }
  return { content: raw.trim() };
}

/**
 * Executes a real teacher distillation query against the connected Universal Inference Server.
 */
export async function queryTeacherCompletion(
  config: InferenceServerConfig,
  prompt: string,
  systemPrompt: string,
  signal?: AbortSignal
): Promise<TeacherCompletionResult> {
  const base = normalizeBaseUrl(config.baseUrl);
  const start = performance.now();

  const sendPayload = async (withLogprobs: boolean) => {
    const body: Record<string, unknown> = {
      model: config.teacherModel,
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: prompt },
      ],
      temperature: config.temperature,
      max_tokens: config.maxTokens,
      stream: false,
    };
    if (withLogprobs) {
      body.logprobs = true;
      body.top_logprobs = 5;
    }

    return fetch(`${base}/chat/completions`, {
      method: 'POST',
      headers: buildHeaders(config.apiKey),
      body: JSON.stringify(body),
      signal,
    });
  };

  let res = await sendPayload(config.requestLogprobs);
  // Gracefully retry without logprobs if the inference server does not support them
  if (!res.ok && config.requestLogprobs && (res.status === 400 || res.status === 422)) {
    res = await sendPayload(false);
  }

  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 180) || res.statusText}`);
  }

  const data = await res.json();
  const choice = data?.choices?.[0];
  const rawContent: string = choice?.message?.content ?? choice?.text ?? '';
  const explicitReasoning: string | undefined =
    choice?.message?.reasoning_content || choice?.message?.reasoning;

  const parsed = extractThinking(rawContent);
  const reasoningTrace = explicitReasoning || parsed.reasoningTrace;
  const tokensGenerated: number =
    data?.usage?.completion_tokens ?? Math.max(1, Math.round(rawContent.length / 4));
  const topLogprobsCaptured = Boolean(choice?.logprobs?.content?.length);

  return {
    content: parsed.content || rawContent,
    reasoningTrace,
    tokensGenerated,
    latencyMs: Math.round(performance.now() - start),
    topLogprobsCaptured,
  };
}
