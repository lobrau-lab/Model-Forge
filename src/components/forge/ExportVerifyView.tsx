import React, { useRef, useState } from 'react';
import {
  Binary,
  FileJson,
  FileCode2,
  Upload,
  CheckCircle2,
  AlertTriangle,
  Copy,
  Check,
  ShieldCheck,
} from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { InspectedFileReport, ModelArchitecture, TensorInfo } from '@/lib/forge/types';
import { exportGGUF } from '@/lib/forge/gguf';
import { exportShardedSafetensors } from '@/lib/forge/safetensors';
import { inspectModelBinary } from '@/lib/forge/inspector';
import { formatBytes, formatParams } from '@/lib/forge/memory';
import { getEffectiveFamilyName } from '@/lib/forge/generator';

interface ExportVerifyViewProps {
  arch: ModelArchitecture;
  generatedTensors: TensorInfo[] | null;
  isForging: boolean;
  onBuildTensors: () => void;
  onExportGGUF: () => void;
  onExportSafetensors: () => void;
  onExportHFConfig: () => void;
  onExportArchJson: () => void;
}

export function ExportVerifyView({
  arch,
  generatedTensors,
  isForging,
  onBuildTensors,
  onExportGGUF,
  onExportSafetensors,
  onExportHFConfig,
  onExportArchJson,
}: ExportVerifyViewProps) {
  const [report, setReport] = useState<InspectedFileReport | null>(null);
  const [isInspecting, setIsInspecting] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const familyName = getEffectiveFamilyName(arch);

  const llamaCliCommand = `# Run inference with llama.cpp (${familyName}, ${arch.exportConfig.quantization})
llama-cli -m ${arch.name}.gguf -c ${arch.maxPositionEmbeddings} -p "Explain neural architecture design:" -n 128

# Or launch an OpenAI-compatible local server
llama-server -m ${arch.name}.gguf -c ${arch.maxPositionEmbeddings} --port 8080`;

  const pythonLoaderSnippet = `from safetensors.torch import load_file
import json

with open("${arch.name}-config.json") as f:
    config = json.load(f)

weights = load_file("${arch.name}.safetensors")
print(f"Loaded {len(weights)} tensors for {config['model_type']}")`;

  const copySnippet = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedCmd(id);
      setTimeout(() => setCopiedCmd(null), 1500);
      toast.success('Command copied to clipboard');
    } catch {
      toast.error('Clipboard unavailable.');
    }
  };

  const runSelfVerification = async (format: 'gguf' | 'safetensors') => {
    if (!generatedTensors) {
      toast.error('Build tensors first to run binary verification.');
      return;
    }
    setIsInspecting(true);
    try {
      if (format === 'gguf') {
        const blob = exportGGUF(arch, generatedTensors);
        const inspected = await inspectModelBinary(blob, `${arch.name}.gguf`);
        setReport(inspected);
        toast[inspected.valid ? 'success' : 'warning'](
          inspected.valid
            ? `GGUF v${inspected.version} binary verified (${inspected.tensorCount} tensors)`
            : 'GGUF verification reported warnings'
        );
      } else {
        const res = exportShardedSafetensors(arch, generatedTensors);
        const firstShard = res.shards[0];
        const inspected = await inspectModelBinary(firstShard.blob, firstShard.filename);
        setReport(inspected);
        toast[inspected.valid ? 'success' : 'warning'](
          inspected.valid
            ? `Safetensors binary verified (${res.shards.length} shard${res.shards.length > 1 ? 's' : ''})`
            : 'Safetensors verification reported warnings'
        );
      }
    } finally {
      setIsInspecting(false);
    }
  };

  const handleFileInspect = async (file: File) => {
    setIsInspecting(true);
    try {
      const inspected = await inspectModelBinary(file, file.name);
      setReport(inspected);
      if (inspected.valid) {
        toast.success(`Parsed ${inspected.format} file: ${inspected.tensorCount} tensors`);
      } else {
        toast.warning(`Parsed ${file.name} with ${inspected.issues.length} issue(s)`);
      }
    } finally {
      setIsInspecting(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      <input
        ref={fileInputRef}
        type="file"
        accept=".gguf,.safetensors"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleFileInspect(f);
          e.target.value = '';
        }}
      />

      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            Export Artifacts & Binary Verification
          </h1>
          <p className="text-xs text-muted-foreground mt-0.5">
            {generatedTensors
              ? `${generatedTensors.length} tensors allocated (${arch.exportConfig.quantization}, ${arch.exportConfig.alignment}B alignment) — ready for export.`
              : 'Build tensors to pack GGUF v3 and Safetensors binaries, or drop any external model file below to inspect it.'}
          </p>
        </div>

        {!generatedTensors && (
          <Button size="sm" onClick={onBuildTensors} disabled={isForging} className="h-8 text-xs">
            {isForging ? 'Building...' : 'Build Tensors Now'}
          </Button>
        )}
      </div>

      {/* Export Action Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="border border-border rounded-lg bg-card p-4 flex flex-col justify-between gap-3">
          <div>
            <div className="text-sm font-semibold text-foreground">GGUF v3 Binary (.gguf)</div>
            <p className="text-xs text-muted-foreground mt-1">
              Spec-compliant header padding, GGML quantization codes ({arch.exportConfig.quantization}),
              and {arch.exportConfig.alignment}-byte tensor alignment for llama.cpp.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              onClick={onExportGGUF}
              disabled={!generatedTensors}
              className="h-8 text-xs flex-1"
            >
              <Binary className="w-3.5 h-3.5 mr-1.5" />
              Download .gguf
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => runSelfVerification('gguf')}
              disabled={!generatedTensors || isInspecting}
              className="h-8 text-xs whitespace-nowrap"
            >
              <ShieldCheck className="w-3.5 h-3.5 mr-1.5" />
              Verify
            </Button>
          </div>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 flex flex-col justify-between gap-3">
          <div>
            <div className="text-sm font-semibold text-foreground">
              Safetensors (.safetensors + Index)
            </div>
            <p className="text-xs text-muted-foreground mt-1">
              8-byte aligned JSON header with automatic multi-shard splitting and Hugging Face{' '}
              <span className="font-mono">index.json</span> when shard limit is exceeded.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              onClick={onExportSafetensors}
              disabled={!generatedTensors}
              className="h-8 text-xs flex-1"
            >
              <FileJson className="w-3.5 h-3.5 mr-1.5" />
              Download .safetensors
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => runSelfVerification('safetensors')}
              disabled={!generatedTensors || isInspecting}
              className="h-8 text-xs whitespace-nowrap"
            >
              <ShieldCheck className="w-3.5 h-3.5 mr-1.5" />
              Verify
            </Button>
          </div>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 flex items-center justify-between gap-3">
          <div>
            <div className="text-xs font-semibold text-foreground">Hugging Face config.json</div>
            <p className="text-xs text-muted-foreground mt-0.5">
              Architecture descriptor for Transformers & vLLM loaders.
            </p>
          </div>
          <Button variant="outline" size="sm" onClick={onExportHFConfig} className="h-8 text-xs shrink-0">
            <FileCode2 className="w-3.5 h-3.5 mr-1.5" />
            Export config.json
          </Button>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 flex items-center justify-between gap-3">
          <div>
            <div className="text-xs font-semibold text-foreground">Architecture Blueprint JSON</div>
            <p className="text-xs text-muted-foreground mt-0.5">
              Portable JSON schema to share or re-import experimental models.
            </p>
          </div>
          <Button variant="outline" size="sm" onClick={onExportArchJson} className="h-8 text-xs shrink-0">
            <FileJson className="w-3.5 h-3.5 mr-1.5" />
            Export Schema
          </Button>
        </div>
      </div>

      {/* Binary File Inspector (Drag & Drop or Self-Verify Output) */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="text-xs font-semibold text-foreground">
              Binary Header Inspector & Checksum Auditor
            </span>
            <span className="text-xs text-muted-foreground ml-2">
              Reads header bytes client-side (supports multi-GB files)
            </span>
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => fileInputRef.current?.click()}
            disabled={isInspecting}
            className="h-7 text-xs"
          >
            <Upload className="w-3.5 h-3.5 mr-1.5" />
            Inspect Local .gguf / .safetensors
          </Button>
        </div>

        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f) handleFileInspect(f);
          }}
          className="p-4"
        >
          {!report ? (
            <div className="border border-dashed border-border rounded-md py-8 px-4 text-center space-y-1.5">
              <p className="text-xs text-foreground">
                Drop any <span className="font-mono">.gguf</span> or{' '}
                <span className="font-mono">.safetensors</span> file here, or click &ldquo;Verify&rdquo; above.
              </p>
              <p className="text-[11px] text-muted-foreground">
                Validates magic bytes, alignment offsets, GGML dtypes, metadata KVs, and SHA-256 checksum.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-border">
                <div className="flex items-center gap-2">
                  {report.valid ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                  )}
                  <span className="text-xs font-mono font-semibold text-foreground">
                    {report.filename}
                  </span>
                  <span className="text-xs text-muted-foreground">
                    · {report.format}
                    {report.version ? ` v${report.version}` : ''} · {formatBytes(report.fileSizeBytes)} ·{' '}
                    {report.tensorCount} tensors · {formatParams(report.totalParams)} params
                  </span>
                </div>
                <span
                  className={`text-xs font-medium ${
                    report.valid ? 'text-emerald-400' : 'text-amber-400'
                  }`}
                >
                  {report.valid ? 'Binary Spec Valid' : `${report.issues.length} Issue(s)`}
                </span>
              </div>

              {report.sha256 && (
                <div className="text-[11px] text-muted-foreground flex items-center gap-2">
                  <span>SHA-256:</span>
                  <span className="font-mono text-foreground/85 break-all">{report.sha256}</span>
                </div>
              )}

              {report.issues.length > 0 && (
                <div className="border border-amber-500/30 bg-amber-500/10 rounded-md p-3 space-y-1">
                  {report.issues.map((issue, idx) => (
                    <div key={idx} className="text-xs text-amber-300">
                      {issue}
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div>
                  <div className="text-xs font-medium text-muted-foreground mb-2">
                    Parsed Metadata ({Object.keys(report.metadata).length})
                  </div>
                  <div className="max-h-48 overflow-y-auto custom-scrollbar border border-border rounded-md divide-y divide-border/60 text-[11px]">
                    {Object.entries(report.metadata).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-3 px-3 py-1.5">
                        <span className="font-mono text-muted-foreground truncate">{k}</span>
                        <span className="font-mono text-foreground shrink-0 max-w-[180px] truncate">
                          {String(v)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="text-xs font-medium text-muted-foreground mb-2">
                    Parsed Tensors ({report.tensors.length})
                  </div>
                  <div className="max-h-48 overflow-y-auto custom-scrollbar border border-border rounded-md divide-y divide-border/60 text-[11px]">
                    {report.tensors.slice(0, 60).map((t) => (
                      <div key={t.name} className="flex items-center justify-between gap-2 px-3 py-1.5">
                        <span className="font-mono text-foreground/90 truncate">{t.name}</span>
                        <span className="tabular-num text-muted-foreground shrink-0">
                          [{t.shape.join('×')}] · {t.dtype} · @{t.offset}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Ready-to-Run Inference Commands */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="border border-border rounded-lg bg-card p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-foreground">llama.cpp CLI Command</span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => copySnippet('llama', llamaCliCommand)}
              className="h-7 text-xs"
            >
              {copiedCmd === 'llama' ? (
                <Check className="w-3.5 h-3.5 mr-1" />
              ) : (
                <Copy className="w-3.5 h-3.5 mr-1" />
              )}
              Copy
            </Button>
          </div>
          <pre className="bg-secondary/70 border border-border rounded-md p-3 text-[11px] font-mono text-foreground/90 overflow-x-auto leading-relaxed">
            {llamaCliCommand}
          </pre>
        </div>

        <div className="border border-border rounded-lg bg-card p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-foreground">Python Safetensors Loader</span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => copySnippet('py', pythonLoaderSnippet)}
              className="h-7 text-xs"
            >
              {copiedCmd === 'py' ? (
                <Check className="w-3.5 h-3.5 mr-1" />
              ) : (
                <Copy className="w-3.5 h-3.5 mr-1" />
              )}
              Copy
            </Button>
          </div>
          <pre className="bg-secondary/70 border border-border rounded-md p-3 text-[11px] font-mono text-foreground/90 overflow-x-auto leading-relaxed">
            {pythonLoaderSnippet}
          </pre>
        </div>
      </div>
    </div>
  );
}
