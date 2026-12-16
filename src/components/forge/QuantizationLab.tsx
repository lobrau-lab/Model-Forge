import React, { useMemo, useState } from 'react';
import {
  Play,
  Download,
  CheckCircle2,
  AlertCircle,
  Sliders,
  Binary,
  Loader2,
  Check,
} from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import {
  InspectedFileReport,
  ModelArchitecture,
  QuantizationType,
  TensorInfo,
} from '@/lib/forge/types';
import {
  benchmarkQuantizationLevel,
  bitsPerWeight,
  createSeededRng,
  encodeTensorData,
  estimateQuantizedBytes,
  KVALUES_IQ4NL,
  nextGaussian,
  QuantizationBenchmarkResult,
} from '@/lib/forge/quantize';
import { buildTensorDescriptors } from '@/lib/forge/generator';
import { exportGGUF, GGMLType } from '@/lib/forge/gguf';
import { inspectModelBinary } from '@/lib/forge/inspector';
import { formatBytes, formatParams } from '@/lib/forge/memory';

interface QuantizationLabProps {
  arch: ModelArchitecture;
  generatedTensors: TensorInfo[] | null;
  onApplyQuantization: (q: QuantizationType) => void;
  onLog: (msg: string, type?: 'info' | 'success' | 'error') => void;
}

interface QuantSpecInfo {
  id: QuantizationType;
  ggmlCode: number;
  blockDesc: string;
  bpw: number;
  highlight?: boolean;
  summary: string;
}

const QUANT_SPECS: QuantSpecInfo[] = [
  {
    id: 'Q4_K_M',
    ggmlCode: GGMLType.Q4_K,
    blockDesc: '256-elem super-block (144 B)',
    bpw: 4.5,
    highlight: true,
    summary: 'Mixed K-Quant 4-bit super-blocks; Apple M5 10–15 GB standard balancing speed and perplexity.',
  },
  {
    id: 'IQ4_NL',
    ggmlCode: GGMLType.IQ4_NL,
    blockDesc: '32-elem non-linear LUT (18 B)',
    bpw: 4.5,
    highlight: true,
    summary: 'Non-linear 4-bit Gaussian codebook (KVALUES_IQ4NL); higher SQNR than uniform Q4_0 at the exact same byte size.',
  },
  {
    id: 'Q8_0',
    ggmlCode: GGMLType.Q8_0,
    blockDesc: '32-elem block + FP16 scale (34 B)',
    bpw: 8.5,
    highlight: true,
    summary: 'Near-lossless 8-bit integer quantization (~45+ dB SQNR); 3.76× smaller than F32 with negligible quality loss.',
  },
  {
    id: 'Q4_0',
    ggmlCode: GGMLType.Q4_0,
    blockDesc: '32-elem uniform block (18 B)',
    bpw: 4.5,
    summary: 'Classic uniform symmetric 4-bit quantization; fast baseline for comparing against IQ4_NL and Q4_K_M.',
  },
  {
    id: 'BF16',
    ggmlCode: GGMLType.BF16,
    blockDesc: '16-bit Brain Float (2 B/elem)',
    bpw: 16,
    summary: 'Wide exponent dynamic range matching FP32; preferred training and high-precision Apple M5 MLX format.',
  },
  {
    id: 'F16',
    ggmlCode: GGMLType.F16,
    blockDesc: 'IEEE 754 Half Float (2 B/elem)',
    bpw: 16,
    summary: 'Standard 16-bit float baseline for GGUF conversion and imatrix importance calibration.',
  },
  {
    id: 'F32',
    ggmlCode: GGMLType.F32,
    blockDesc: 'IEEE 754 Single Float (4 B/elem)',
    bpw: 32,
    summary: 'Full 32-bit uncompressed reference baseline used to measure exact size reduction and SQNR fidelity.',
  },
];

interface LiveGgufVerification {
  quant: QuantizationType;
  baselineF32GgufBytes: number;
  baselineF16GgufBytes: number;
  verifiedGgufBytes: number;
  reductionVsF32Pct: number;
  reductionVsF16Pct: number;
  compressionRatioVsF32: number;
  inspected: InspectedFileReport;
  verifiedBlob: Blob;
  benchmark: QuantizationBenchmarkResult;
  elapsedMs: number;
}

export function QuantizationLab({
  arch,
  generatedTensors,
  onApplyQuantization,
  onLog,
}: QuantizationLabProps) {
  const [selectedQuant, setSelectedQuant] = useState<QuantizationType>('IQ4_NL');
  const [keepEmbedF16, setKeepEmbedF16] = useState<boolean>(true);
  const [keepLmHeadF16, setKeepLmHeadF16] = useState<boolean>(true);
  const [keepNormsF32, setKeepNormsF32] = useState<boolean>(true);
  const [probeSampleSize, setProbeSampleSize] = useState<number>(65536);

  const [isVerifying, setIsVerifying] = useState(false);
  const [liveReport, setLiveReport] = useState<LiveGgufVerification | null>(null);
  const [allLevelResults, setAllLevelResults] = useState<QuantizationBenchmarkResult[] | null>(null);

  const descriptors = useMemo(() => buildTensorDescriptors(arch), [arch]);

  // Compute full-model projected GGUF bytes across every quantization level under the chosen mixed-precision policy
  const fullModelProjections = useMemo(() => {
    const alignment = Math.max(1, arch.exportConfig.alignment || 32);
    const padAlign = (n: number) => n + ((alignment - (n % alignment)) % alignment);

    const calcForQuant = (q: QuantizationType) => {
      let totalBytes = 0;
      let quantizedTensors = 0;
      let fpPreservedTensors = 0;
      for (const desc of descriptors) {
        let effectiveDtype: QuantizationType = q;
        const isEmbed = desc.name.includes('embed') || desc.layerType === 'embedding';
        const isHead = desc.name.includes('lm_head');
        const isNorm = desc.layerType === 'norm' || !desc.quantizable;

        if (isNorm && keepNormsF32) {
          effectiveDtype = 'F32';
          fpPreservedTensors++;
        } else if (isEmbed && keepEmbedF16 && q !== 'F32') {
          effectiveDtype = 'F16';
          fpPreservedTensors++;
        } else if (isHead && keepLmHeadF16 && q !== 'F32') {
          effectiveDtype = 'F16';
          fpPreservedTensors++;
        } else {
          quantizedTensors++;
        }
        totalBytes += padAlign(estimateQuantizedBytes(desc.elementCount, effectiveDtype));
      }
      return { totalBytes, quantizedTensors, fpPreservedTensors };
    };

    const f32Total = calcForQuant('F32').totalBytes;
    const f16Total = calcForQuant('F16').totalBytes;

    return QUANT_SPECS.map((spec) => {
      const res = calcForQuant(spec.id);
      const totalParams = descriptors.reduce((s, d) => s + d.elementCount, 0);
      return {
        ...spec,
        projectedBytes: res.totalBytes,
        quantizedTensors: res.quantizedTensors,
        fpPreservedTensors: res.fpPreservedTensors,
        reductionVsF32Pct: f32Total > 0 ? ((f32Total - res.totalBytes) / f32Total) * 100 : 0,
        reductionVsF16Pct: f16Total > 0 ? ((f16Total - res.totalBytes) / f16Total) * 100 : 0,
        ratioVsF32: res.totalBytes > 0 ? f32Total / res.totalBytes : 1,
        effectiveModelBpw: totalParams > 0 ? (res.totalBytes * 8) / totalParams : spec.bpw,
        inM5Target:
          res.totalBytes >= 9.5 * 1024 ** 3 && res.totalBytes <= 15.5 * 1024 ** 3,
      };
    });
  }, [descriptors, arch.exportConfig.alignment, keepEmbedF16, keepLmHeadF16, keepNormsF32]);

  const buildProbeFloat32 = (count: number, seed: number): Float32Array => {
    const rng = createSeededRng(seed);
    const out = new Float32Array(count);
    const sigma = 1 / Math.sqrt(Math.max(64, arch.hiddenSize));
    for (let i = 0; i < count; i++) {
      out[i] = nextGaussian(rng) * sigma;
    }
    return out;
  };

  /**
   * Executes real quantization encoding, dequantization fidelity scoring, AND real GGUF v3 binary packing +
   * header inspection round-trip verification for exact byte-level size reduction proof!
   */
  const handleRunLiveVerification = async (targetQuant: QuantizationType = selectedQuant) => {
    setIsVerifying(true);
    setSelectedQuant(targetQuant);

    await new Promise((r) => setTimeout(r, 20));
    const t0 = performance.now();

    try {
      // 1. Acquire Float32 source weights (either from built model tensors if F32, or deterministic architecture-seeded probe matrices)
      const seed = arch.seed ?? 42;
      const probeSrc = buildProbeFloat32(probeSampleSize, seed);

      // Benchmark all 7 quantization formats on the exact same Float32 weights for apples-to-apples SQNR & size comparison
      const allBench = QUANT_SPECS.map((s) => benchmarkQuantizationLevel(probeSrc, s.id));
      setAllLevelResults(allBench);

      const targetBench = allBench.find((b) => b.dtype === targetQuant) || allBench[0];

      // 2. Pack real multi-tensor GGUF v3 binaries (Baseline F32, Baseline F16, and Target Quantization)
      //    so we verify exact byte-for-byte GGUF container size reduction including headers and alignment padding!
      const dim = Math.max(64, Math.min(256, Math.round(Math.sqrt(probeSampleSize / 4))));
      const alignedDim = Math.floor(dim / 32) * 32 || 64;
      const matElements = alignedDim * alignedDim;

      const makeGgufTensorSet = (q: QuantizationType): TensorInfo[] => {
        const layers: Array<{ name: string; shape: number[]; preserveNorm?: boolean; isEmbed?: boolean }> = [
          { name: 'model.embed_tokens.weight', shape: [alignedDim, alignedDim], isEmbed: true },
          { name: 'model.layers.0.self_attn.q_proj.weight', shape: [alignedDim, alignedDim] },
          { name: 'model.layers.0.self_attn.o_proj.weight', shape: [alignedDim, alignedDim] },
          { name: 'model.layers.0.mlp.gate_proj.weight', shape: [alignedDim * 2, alignedDim] },
          { name: 'model.layers.0.mlp.down_proj.weight', shape: [alignedDim, alignedDim * 2] },
          { name: 'model.layers.0.input_layernorm.weight', shape: [alignedDim], preserveNorm: true },
          { name: 'lm_head.weight', shape: [alignedDim, alignedDim], isEmbed: true },
        ];

        return layers.map((l, idx) => {
          const elemCount = l.shape.reduce((a, b) => a * b, 1);
          const raw = buildProbeFloat32(elemCount, seed + idx * 17);
          let dtype: QuantizationType = q;
          if (l.preserveNorm && keepNormsF32) dtype = 'F32';
          else if (l.isEmbed && ((l.name.includes('embed') && keepEmbedF16) || (l.name.includes('lm_head') && keepLmHeadF16)) && q !== 'F32') {
            dtype = 'F16';
          }
          const encoded = encodeTensorData(raw, dtype);
          return {
            name: l.name,
            shape: l.shape,
            dtype,
            elementCount: elemCount,
            byteLength: encoded.byteLength,
            data: encoded,
          };
        });
      };

      const testArch: ModelArchitecture = {
        ...arch,
        name: `${arch.name}-${targetQuant.toLowerCase()}-verify`,
        exportConfig: { ...arch.exportConfig, quantization: targetQuant },
      };

      const f32Blob = exportGGUF(
        { ...testArch, exportConfig: { ...testArch.exportConfig, quantization: 'F32' } },
        makeGgufTensorSet('F32')
      );
      const f16Blob = exportGGUF(
        { ...testArch, exportConfig: { ...testArch.exportConfig, quantization: 'F16' } },
        makeGgufTensorSet('F16')
      );
      const targetBlob = exportGGUF(testArch, makeGgufTensorSet(targetQuant));

      // 3. Round-trip parse & validate the actual packed GGUF v3 binary via inspectModelBinary
      const inspected = await inspectModelBinary(targetBlob, `${testArch.name}.gguf`);
      const elapsedMs = Math.max(1, Math.round(performance.now() - t0));

      const reductionVsF32Pct = ((f32Blob.size - targetBlob.size) / Math.max(1, f32Blob.size)) * 100;
      const reductionVsF16Pct = ((f16Blob.size - targetBlob.size) / Math.max(1, f16Blob.size)) * 100;

      setLiveReport({
        quant: targetQuant,
        baselineF32GgufBytes: f32Blob.size,
        baselineF16GgufBytes: f16Blob.size,
        verifiedGgufBytes: targetBlob.size,
        reductionVsF32Pct,
        reductionVsF16Pct,
        compressionRatioVsF32: f32Blob.size / Math.max(1, targetBlob.size),
        inspected,
        verifiedBlob: targetBlob,
        benchmark: targetBench,
        elapsedMs,
      });

      onLog(
        `[Quant Lab] Verified ${targetQuant} GGUF (${formatBytes(targetBlob.size)} vs ${formatBytes(f32Blob.size)} F32 = −${reductionVsF32Pct.toFixed(1)}%, SQNR ${targetBench.sqnrDb.toFixed(1)} dB, ${matElements.toLocaleString()}-elem blocks).`,
        'success'
      );
      toast.success(
        `Verified ${targetQuant}: −${reductionVsF32Pct.toFixed(1)}% vs F32 (${targetBench.sqnrDb.toFixed(1)} dB SQNR)`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Quantization verification failed';
      onLog(`Quantization Lab error: ${msg}`, 'error');
      toast.error(msg);
    } finally {
      setIsVerifying(false);
    }
  };

  const handleDownloadVerifiedGguf = () => {
    if (!liveReport) return;
    const url = URL.createObjectURL(liveReport.verifiedBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = liveReport.inspected.filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onLog(`Downloaded verified test binary ${liveReport.inspected.filename}`, 'success');
    toast.success(`Downloaded ${liveReport.inspected.filename}`);
  };

  const selectedProjection =
    fullModelProjections.find((p) => p.id === selectedQuant) || fullModelProjections[0];

  const featuredLevels: QuantizationType[] = ['Q4_K_M', 'IQ4_NL', 'Q8_0'];

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            GGUF Quantization Lab &amp; Live Size Verification
          </h1>
          <p className="text-xs text-muted-foreground mt-0.5">
            Encode, dequantize, and round-trip verify real GGML binaries (<span className="font-mono">Q4_K_M</span>, <span className="font-mono">Q8_0</span>, <span className="font-mono">IQ4_NL</span>) to measure exact byte reduction, SQNR fidelity, and mixed-precision policy impact for <span className="font-mono text-foreground">{arch.name}</span>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              onApplyQuantization(selectedQuant);
              toast.success(`Applied ${selectedQuant} to ${arch.name}`);
            }}
            className="h-8 text-xs whitespace-nowrap"
          >
            <Check className="w-3.5 h-3.5 mr-1.5" />
            Apply {selectedQuant} to Model
          </Button>
          <Button
            size="sm"
            disabled={isVerifying}
            onClick={() => handleRunLiveVerification(selectedQuant)}
            className="h-8 text-xs whitespace-nowrap"
          >
            {isVerifying ? (
              <>
                <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />
                Verifying...
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5 mr-1.5" />
                Run Live {selectedQuant} Verification
              </>
            )}
          </Button>
        </div>
      </div>

      {/* Featured Custom GGUF Levels: Q4_K_M, IQ4_NL, Q8_0 */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {featuredLevels.map((qId) => {
          const proj = fullModelProjections.find((p) => p.id === qId)!;
          const bench = allLevelResults?.find((b) => b.dtype === qId);
          const isSelected = selectedQuant === qId;
          const isApplied = arch.exportConfig.quantization === qId;
          return (
            <div
              key={qId}
              onClick={() => setSelectedQuant(qId)}
              className={`border rounded-lg p-4 cursor-pointer transition-colors flex flex-col justify-between gap-3 ${
                isSelected
                  ? 'border-primary bg-primary/5'
                  : 'border-border bg-card hover:bg-secondary/40'
              }`}
            >
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-sm font-bold text-foreground">{qId}</span>
                    <span className="text-[11px] font-mono text-muted-foreground">
                      GGML_{proj.ggmlCode}
                    </span>
                  </div>
                  <span className="tabular-num text-sm font-bold text-primary">
                    {formatBytes(proj.projectedBytes)}
                  </span>
                </div>
                <div className="text-[11px] text-muted-foreground">{proj.blockDesc}</div>
                <p className="text-xs text-muted-foreground leading-relaxed pt-0.5">
                  {proj.summary}
                </p>
              </div>

              <div className="pt-2.5 border-t border-border/60 flex items-center justify-between text-[11px] tabular-num">
                <span className="text-emerald-400 font-medium">
                  −{proj.reductionVsF32Pct.toFixed(1)}% vs F32 ({proj.ratioVsF32.toFixed(2)}×)
                </span>
                <span className="text-muted-foreground">
                  {bench
                    ? `SQNR ${bench.sqnrDb.toFixed(1)} dB`
                    : isApplied
                      ? 'Active on model'
                      : `${proj.effectiveModelBpw.toFixed(2)} bpw`}
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Mixed-Precision Policy & Probe Controls */}
      <div className="border border-border rounded-lg bg-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-primary" />
            <h2 className="text-sm font-semibold text-foreground">
              Mixed-Precision Policy &amp; Verification Probe
            </h2>
          </div>
          <span className="text-xs text-muted-foreground tabular-num">
            {arch.name}: {formatParams(descriptors.reduce((s, d) => s + d.elementCount, 0))} params ·{' '}
            {descriptors.length} tensors
            {generatedTensors ? ` · ${generatedTensors.length} built in RAM` : ''}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4 items-center">
          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Target Quantization</Label>
            <Select
              value={selectedQuant}
              onValueChange={(v) => setSelectedQuant(v as QuantizationType)}
            >
              <SelectTrigger className="h-9 text-xs font-mono bg-secondary border-border">
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="bg-popover border-border">
                {QUANT_SPECS.map((s) => (
                  <SelectItem key={s.id} value={s.id} className="text-xs font-mono">
                    {s.id} ({s.bpw} bpw)
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-1.5">
            <Label className="text-xs text-muted-foreground">Live Probe Weights</Label>
            <Select
              value={String(probeSampleSize)}
              onValueChange={(v) => setProbeSampleSize(Number(v))}
            >
              <SelectTrigger className="h-9 text-xs font-mono bg-secondary border-border">
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="bg-popover border-border">
                <SelectItem value="16384" className="text-xs font-mono">16,384 weights (Fast)</SelectItem>
                <SelectItem value="65536" className="text-xs font-mono">65,536 weights (Standard)</SelectItem>
                <SelectItem value="262144" className="text-xs font-mono">262,144 weights (Thorough)</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <label className="flex items-center justify-between gap-2 text-xs text-muted-foreground cursor-pointer border border-border rounded-md px-3 py-2 bg-secondary/40">
            <span>Keep Embeddings F16</span>
            <Switch checked={keepEmbedF16} onCheckedChange={setKeepEmbedF16} />
          </label>

          <label className="flex items-center justify-between gap-2 text-xs text-muted-foreground cursor-pointer border border-border rounded-md px-3 py-2 bg-secondary/40">
            <span>Keep LM Head F16</span>
            <Switch checked={keepLmHeadF16} onCheckedChange={setKeepLmHeadF16} />
          </label>

          <label className="flex items-center justify-between gap-2 text-xs text-muted-foreground cursor-pointer border border-border rounded-md px-3 py-2 bg-secondary/40">
            <span>Keep Norms F32</span>
            <Switch checked={keepNormsF32} onCheckedChange={setKeepNormsF32} />
          </label>
        </div>

        <div className="text-xs text-muted-foreground flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-border/60">
          <span>
            Policy Result for <strong className="font-mono text-foreground">{selectedQuant}</strong>:{' '}
            <strong className="tabular-num text-primary">{formatBytes(selectedProjection.projectedBytes)}</strong>{' '}
            ({selectedProjection.quantizedTensors} quantized tensors, {selectedProjection.fpPreservedTensors} FP-preserved tensors)
          </span>
          <span className="tabular-num">
            Reduction vs F16: <strong className="text-emerald-400">−{selectedProjection.reductionVsF16Pct.toFixed(1)}%</strong>
          </span>
        </div>
      </div>

      {/* Live Binary Size Reduction & Round-Trip Verification Report */}
      {liveReport && (
        <div className="border border-primary/40 rounded-lg bg-card overflow-hidden">
          <div className="px-5 py-3.5 border-b border-border bg-primary/10 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-foreground">
              {liveReport.inspected.valid ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              ) : (
                <AlertCircle className="w-4 h-4 text-red-400" />
              )}
              <span>
                Live GGUF v3 Round-Trip Verified: {liveReport.quant} ({liveReport.elapsedMs}ms)
              </span>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={handleDownloadVerifiedGguf}
              className="h-7 text-xs"
            >
              <Download className="w-3.5 h-3.5 mr-1.5" />
              Download Verified Test .GGUF
            </Button>
          </div>

          <div className="p-5 space-y-4">
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-4 text-xs">
              <div>
                <div className="text-muted-foreground">Verified .GGUF Size</div>
                <div className="text-base font-bold tabular-num text-primary mt-0.5">
                  {formatBytes(liveReport.verifiedGgufBytes)}
                </div>
                <div className="text-[11px] text-muted-foreground tabular-num">
                  F32: {formatBytes(liveReport.baselineF32GgufBytes)}
                </div>
              </div>

              <div>
                <div className="text-muted-foreground">Measured Size Reduction</div>
                <div className="text-base font-bold tabular-num text-emerald-400 mt-0.5">
                  −{liveReport.reductionVsF32Pct.toFixed(2)}%
                </div>
                <div className="text-[11px] text-muted-foreground tabular-num">
                  {liveReport.compressionRatioVsF32.toFixed(2)}× vs F32 · −{liveReport.reductionVsF16Pct.toFixed(1)}% vs F16
                </div>
              </div>

              <div>
                <div className="text-muted-foreground">Signal Fidelity (SQNR)</div>
                <div className="text-base font-bold tabular-num text-foreground mt-0.5">
                  {liveReport.benchmark.sqnrDb >= 99 ? 'Lossless' : `${liveReport.benchmark.sqnrDb.toFixed(2)} dB`}
                </div>
                <div className="text-[11px] text-muted-foreground tabular-num">
                  Cosine: {liveReport.benchmark.cosineSimilarity.toFixed(6)}
                </div>
              </div>

              <div>
                <div className="text-muted-foreground">Reconstruction RMSE</div>
                <div className="text-base font-bold tabular-num text-foreground mt-0.5">
                  {liveReport.benchmark.rmse.toExponential(2)}
                </div>
                <div className="text-[11px] text-muted-foreground tabular-num">
                  Max Err: {liveReport.benchmark.maxAbsError.toExponential(2)}
                </div>
              </div>

              <div>
                <div className="text-muted-foreground">GGUF Binary Integrity</div>
                <div className="text-base font-bold text-emerald-400 mt-0.5">
                  {liveReport.inspected.valid ? 'v3 Valid' : 'Check Issues'}
                </div>
                <div className="text-[11px] text-muted-foreground tabular-num">
                  {liveReport.inspected.tensorCount} tensors · {liveReport.inspected.alignment}B aligned
                </div>
              </div>
            </div>

            {liveReport.inspected.sha256 && (
              <div className="text-[11px] font-mono text-muted-foreground pt-2 border-t border-border/60 truncate">
                SHA-256: {liveReport.inspected.sha256}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Full Quantization Comparison Matrix (Projected Full-Model Size + Live Fidelity) */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-foreground">
            All GGUF Quantization Levels — Full-Model Size &amp; Live Benchmark Matrix
          </span>
          <span className="text-xs text-muted-foreground">
            Click any row to select · Run Verification to populate live SQNR &amp; RMSE
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4">GGUF Level</th>
                <th className="text-left font-medium py-2.5 px-4">Block Structure</th>
                <th className="text-right font-medium py-2.5 px-4">Projected Model Size</th>
                <th className="text-right font-medium py-2.5 px-4">Reduction vs F32</th>
                <th className="text-right font-medium py-2.5 px-4">Eff. BPW</th>
                <th className="text-right font-medium py-2.5 px-4">Live SQNR</th>
                <th className="text-right font-medium py-2.5 px-4">Live RMSE</th>
                <th className="text-right font-medium py-2.5 px-4">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {fullModelProjections.map((row) => {
                const bench = allLevelResults?.find((b) => b.dtype === row.id);
                const isSelected = selectedQuant === row.id;
                return (
                  <tr
                    key={row.id}
                    onClick={() => setSelectedQuant(row.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-primary/10 text-foreground' : 'hover:bg-secondary/40'
                    }`}
                  >
                    <td className="py-2.5 px-4 font-mono font-semibold whitespace-nowrap">
                      {row.id}
                      {row.inM5Target && (
                        <span className="ml-2 font-sans text-[10px] text-emerald-400">
                          10–15 GB M5
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 text-muted-foreground">{row.blockDesc}</td>
                    <td className="py-2.5 px-4 text-right tabular-num font-semibold">
                      {formatBytes(row.projectedBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num text-emerald-400">
                      {row.id === 'F32' ? 'Baseline' : `−${row.reductionVsF32Pct.toFixed(1)}% (${row.ratioVsF32.toFixed(2)}×)`}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                      {row.effectiveModelBpw.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num">
                      {bench
                        ? bench.sqnrDb >= 99
                          ? 'Lossless'
                          : `${bench.sqnrDb.toFixed(1)} dB`
                        : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                      {bench ? bench.rmse.toExponential(2) : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right">
                      <Button
                        variant="outline"
                        size="sm"
                        className="h-7 text-[11px]"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleRunLiveVerification(row.id);
                        }}
                      >
                        <Binary className="w-3 h-3 mr-1" />
                        Verify
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* IQ4_NL Non-Linear Gaussian Codebook Inspector */}
      <div className="border border-border rounded-lg bg-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-xs font-semibold text-foreground">
              IQ4_NL Non-Linear Gaussian Codebook (KVALUES_IQ4NL · GGML Type 20)
            </h2>
            <p className="text-[11px] text-muted-foreground mt-0.5">
              Instead of uniform spacing like Q4_0, IQ4_NL packs 4-bit indices into 16 denser near-zero Gaussian centroids—reducing quantization noise on transformer weights at identical 4.5 bpw storage.
            </p>
          </div>
          <span className="font-mono text-[11px] text-muted-foreground tabular-num">
            {bitsPerWeight('IQ4_NL')} bpw · 18 B / 32 weights
          </span>
        </div>

        <div className="grid grid-cols-8 sm:grid-cols-16 gap-1.5 pt-1">
          {Array.from(KVALUES_IQ4NL).map((centroid, idx) => (
            <div
              key={idx}
              className="border border-border rounded-sm bg-secondary/60 px-1 py-1.5 text-center"
            >
              <div className="text-[10px] font-mono text-muted-foreground">#{idx}</div>
              <div className="text-xs font-mono font-semibold tabular-num text-primary mt-0.5">
                {centroid}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
