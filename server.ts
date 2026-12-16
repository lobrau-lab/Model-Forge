import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import {
  generateDomainBenchmarks,
  runStrictEnglishAudit,
  SpecializationMode,
  synthesizeDatasetSamples,
} from './server/gemini.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_MODES = new Set<SpecializationMode>(['english', 'code', 'hybrid']);
const ALLOWED_LANGUAGES = new Set([
  'Python',
  'Zsh/Bash',
  'Swift',
  'C/C++',
  'Rust',
  'TypeScript/JavaScript',
  'SQL',
]);

function mapApiError(err: unknown): { status: number; message: string } {
  const msg = err instanceof Error ? err.message : 'Unexpected server error';
  if (/API_KEY_INVALID|PERMISSION_DENIED|not configured/i.test(msg)) {
    return {
      status: 403,
      message: `${msg} Please check your GEMINI_API_KEY in Settings > Secrets.`,
    };
  }
  if (/RESOURCE_EXHAUSTED|429/i.test(msg)) {
    return {
      status: 429,
      message: 'Gemini API rate limit or quota reached. Wait a moment or upgrade your API key in Settings > Secrets.',
    };
  }
  return { status: 500, message: msg };
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT || 3000);

  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.post('/api/synthesize', async (req, res) => {
    try {
      const body = req.body ?? {};
      const mode = body.mode as SpecializationMode;
      if (!ALLOWED_MODES.has(mode)) {
        return res.status(400).json({ error: 'Invalid specialization mode.' });
      }

      const topic = typeof body.topic === 'string' ? body.topic.trim().slice(0, 500) : '';
      if (!topic) {
        return res.status(400).json({ error: 'Topic or seed prompt is required.' });
      }

      const style =
        typeof body.style === 'string' && body.style.trim()
          ? body.style.trim().slice(0, 300)
          : 'High-precision domain specialist';
      const rawCount = Number(body.sampleCount ?? 4);
      const sampleCount = Number.isFinite(rawCount)
        ? Math.max(1, Math.min(10, Math.round(rawCount)))
        : 4;
      const hybridCodeWeight = Math.max(
        10,
        Math.min(90, Math.round(Number(body.hybridCodeWeight ?? 70)))
      );

      const rawLangs = Array.isArray(body.languages) ? body.languages : [];
      const languages = rawLangs
        .filter((l: unknown): l is string => typeof l === 'string' && ALLOWED_LANGUAGES.has(l))
        .slice(0, 7);

      const samples = await synthesizeDatasetSamples({
        mode,
        topic,
        style,
        sampleCount,
        languages,
        hybridCodeWeight,
      });

      return res.json({ samples });
    } catch (err) {
      const mapped = mapApiError(err);
      return res.status(mapped.status).json({ error: mapped.message });
    }
  });

  app.post('/api/audit', (req, res) => {
    try {
      const body = req.body ?? {};
      const mode = body.mode as SpecializationMode;
      if (!ALLOWED_MODES.has(mode)) {
        return res.status(400).json({ error: 'Invalid specialization mode.' });
      }
      if (!Array.isArray(body.samples) || body.samples.length === 0 || body.samples.length > 200) {
        return res.status(400).json({ error: 'Provide between 1 and 200 samples to audit.' });
      }

      const audited = body.samples.map((s: Record<string, unknown>) =>
        runStrictEnglishAudit({
          id: typeof s.id === 'string' ? s.id.slice(0, 64) : undefined,
          mode,
          taskTag: typeof s.taskTag === 'string' ? s.taskTag.slice(0, 64) : 'custom_sample',
          language: typeof s.language === 'string' ? s.language.slice(0, 40) : undefined,
          system: typeof s.system === 'string' ? s.system.slice(0, 1000) : '',
          prompt: typeof s.prompt === 'string' ? s.prompt.slice(0, 8000) : '',
          response: typeof s.response === 'string' ? s.response.slice(0, 16000) : '',
          split: s.split === 'eval' ? 'eval' : 'train',
        })
      );

      return res.json({ samples: audited });
    } catch (err) {
      const mapped = mapApiError(err);
      return res.status(mapped.status).json({ error: mapped.message });
    }
  });

  app.post('/api/benchmarks', async (req, res) => {
    try {
      const body = req.body ?? {};
      const mode = body.mode as SpecializationMode;
      if (!ALLOWED_MODES.has(mode)) {
        return res.status(400).json({ error: 'Invalid specialization mode.' });
      }
      const topic =
        typeof body.topic === 'string' && body.topic.trim()
          ? body.topic.trim().slice(0, 400)
          : 'General English reasoning and software engineering';
      const rawLangs = Array.isArray(body.languages) ? body.languages : [];
      const languages = rawLangs
        .filter((l: unknown): l is string => typeof l === 'string' && ALLOWED_LANGUAGES.has(l))
        .slice(0, 7);

      const benchmarks = await generateDomainBenchmarks({ mode, topic, languages });
      return res.json({ benchmarks });
    } catch (err) {
      const mapped = mapApiError(err);
      return res.status(mapped.status).json({ error: mapped.message });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false, ws: false },
      appType: 'spa',
    });
    // Serve a WebSocket-free /@vite/client module in dev middleware mode so CSS injection
    // (updateStyle/removeStyle) and import.meta.hot work without failing HMR WebSockets.
    app.get('/@vite/client', (_req, res) => {
      res.type('application/javascript').send(`
const sheetsMap = new Map();
export function updateStyle(id, content) {
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement('style');
    style.setAttribute('type', 'text/css');
    style.setAttribute('data-vite-dev-id', id);
    style.textContent = content;
    document.head.appendChild(style);
    sheetsMap.set(id, style);
  } else {
    style.textContent = content;
  }
}
export function removeStyle(id) {
  const style = sheetsMap.get(id);
  if (style) {
    style.remove();
    sheetsMap.delete(id);
  }
}
export function createHotContext() {
  const noop = () => {};
  return {
    data: {},
    accept: noop,
    acceptExports: noop,
    dispose: noop,
    prune: noop,
    invalidate: noop,
    on: noop,
    off: noop,
    send: noop,
    decline: noop,
  };
}
export function injectQuery(url, query) {
  if (!url || (url[0] !== '.' && url[0] !== '/')) return url;
  const [pathPart, hash] = url.split('#');
  const [pathname, search] = pathPart.split('?');
  return pathname + '?' + query + (search ? '&' + search : '') + (hash ? '#' + hash : '');
}
export class ErrorOverlay extends HTMLElement {}
`);
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`LLM Specialization Workbench server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
