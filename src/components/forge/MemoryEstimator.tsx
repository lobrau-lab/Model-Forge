import React, { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Label } from '@/components/ui/label';
import { ModelArchitecture, QuantizationType } from '@/lib/forge/types';
import {
  estimateHardwareTokPerSec,
  estimateMemoryProfile,
  formatBytes,
  formatParams,
  HARDWARE_PROFILES,
  REFERENCE_BARS,
} from '@/lib/forge/memory';
import { auditArchitecture } from '@/lib/forge/generator';

interface MemoryEstimatorProps {
  arch: ModelArchitecture;
  onSelectQuantization: (q: QuantizationType) => void;
}

const QUANT_LIST: QuantizationType[] = ['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0', 'Q4_K_M'];

export function MemoryEstimator({ arch, onSelectQuantization }: MemoryEstimatorProps) {
  const [contextTokens, setContextTokens] = useState(
    Math.min(arch.maxPositionEmbeddings, 32768)
  );
  const [batchSize, setBatchSize] = useState(1);
  const [kvPrecision, setKvPrecision] = useState<number>(2);

  const audit = useMemo(() => auditArchitecture(arch), [arch]);
  const profiles = useMemo(() => {
    return QUANT_LIST.map((q) =>
      estimateMemoryProfile(arch, q, contextTokens, batchSize, kvPrecision)
    );
  }, [arch, contextTokens, batchSize, kvPrecision]);

  const activeProfile =
    profiles.find((p) => p.quantization === arch.exportConfig.quantization) || profiles[0];

  const q4Profile32k = useMemo(
    () => estimateMemoryProfile(arch, 'Q4_K_M', 32768, 1, 2),
    [arch]
  );

  const m5ProHw = HARDWARE_PROFILES.find((h) => h.name.includes('M5 Pro')) || HARDWARE_PROFILES[2];
  const yourM5ProTok = estimateHardwareTokPerSec(arch, q4Profile32k, m5ProHw);
  const yourQ4GB = q4Profile32k.weightsBytes / (1024 * 1024 * 1024);
  const yourKv32kGB = q4Profile32k.kvCacheBytes / (1024 * 1024 * 1024);

  const kvModeLabel =
    arch.architecture === 'mamba'
      ? 'O(1) Recurrent SSM State'
      : arch.architecture === 'hybrid-deltanet'
        ? `Hybrid ${arch.hybridRatio ?? 3}:1 DeltaNet O(1) + GQA KV Cache`
        : arch.architecture === 'deepseek-mla'
          ? `MLA Latent Cache (rank ${arch.kvLoraRank || 64})`
          : arch.slidingWindow
            ? `Sliding Window (${arch.slidingWindow} tok)`
            : `GQA/MHA KV Cache (${arch.numKVHeads || arch.numHeads} KV heads)`;

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            Apple Silicon M5 Memory, KV Cache & Benchmark Comparison
          </h1>
          <p className="text-xs text-muted-foreground mt-1">
            {kvModeLabel} · {(activeProfile.flopsPerToken / 1e9).toFixed(3)} GFLOPs/token
            {activeProfile.mtpSpeedupFactor > 1 && (
              <> · {activeProfile.mtpSpeedupFactor.toFixed(2)}× MTP speculative boost</>
            )}
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border">
          {[
            { label: 'FP16 KV', bytes: 2 },
            { label: 'Q8 KV', bytes: 1 },
            { label: 'Q4 KV', bytes: 0.5 },
          ].map((opt) => (
            <button
              key={opt.label}
              type="button"
              onClick={() => setKvPrecision(opt.bytes)}
              className={`px-2.5 py-1 text-xs rounded-sm transition-colors whitespace-nowrap ${
                kvPrecision === opt.bytes
                  ? 'bg-accent text-foreground font-medium'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Qwen 2.5 (Low Bar) vs Active Model vs Qwen 3.5 (High Bar) M5 Comparison */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-foreground">
            M5 Target Bar Comparison (Q4_K_M @ 32K Context, Apple M5 Pro 48GB)
          </span>
          <span
            className={`text-xs font-medium ${
              q4Profile32k.inM5SweetSpot ? 'text-emerald-400' : 'text-muted-foreground'
            }`}
          >
            {q4Profile32k.inM5SweetSpot
              ? `Inside 10–15 GB M5 Sweet Spot (${yourQ4GB.toFixed(2)} GB)`
              : `Current Q4_K_M Footprint: ${yourQ4GB.toFixed(2)} GB (Target: 10–15 GB)`}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4">Model / Reference</th>
                <th className="text-right font-medium py-2.5 px-4">Total / Active</th>
                <th className="text-right font-medium py-2.5 px-4">Q4_K_M Size</th>
                <th className="text-right font-medium py-2.5 px-4">32K KV Cache</th>
                <th className="text-right font-medium py-2.5 px-4">Est. M5 Pro Speed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {REFERENCE_BARS.map((ref) => (
                <tr key={ref.id} className="text-muted-foreground">
                  <td className="py-2.5 px-4">
                    <div className="font-medium text-foreground/85">
                      {ref.name}{' '}
                      <span className="text-[11px] text-muted-foreground">({ref.role})</span>
                    </div>
                    <div className="text-[11px]">{ref.architectureSummary}</div>
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num">
                    {ref.totalParamsB.toFixed(1)}B / {ref.activeParamsB.toFixed(1)}B
                  </td>
                  <td className="py-2.5 px-4 text-right tabular-num">{ref.q4SizeGB.toFixed(1)} GB</td>
                  <td className="py-2.5 px-4 text-right tabular-num">{ref.kvCache32kGB.toFixed(2)} GB</td>
                  <td className="py-2.5 px-4 text-right tabular-num">~{ref.m5ProTokPerSec.toFixed(0)} tok/s</td>
                </tr>
              ))}
              <tr className="bg-primary/10 text-foreground">
                <td className="py-2.5 px-4">
                  <div className="font-semibold text-foreground">{arch.name} (Active Design)</div>
                  <div className="text-[11px] text-muted-foreground">
                    {audit.effectiveVirtualLayers}L virtual · {arch.architecture} ·{' '}
                    {arch.mtpHeads ? `${arch.mtpHeads} MTP heads` : 'No MTP'}
                  </div>
                </td>
                <td className="py-2.5 px-4 text-right tabular-num font-medium">
                  {formatParams(audit.paramCount)} / {formatParams(audit.activeParamCount)}
                </td>
                <td className="py-2.5 px-4 text-right tabular-num font-semibold text-primary">
                  {yourQ4GB >= 0.1 ? `${yourQ4GB.toFixed(2)} GB` : formatBytes(q4Profile32k.weightsBytes)}
                </td>
                <td className="py-2.5 px-4 text-right tabular-num">
                  {yourKv32kGB >= 0.01 ? `${yourKv32kGB.toFixed(2)} GB` : formatBytes(q4Profile32k.kvCacheBytes)}
                </td>
                <td className="py-2.5 px-4 text-right tabular-num font-semibold text-emerald-400">
                  ~{yourM5ProTok >= 100 ? Math.round(yourM5ProTok) : yourM5ProTok.toFixed(1)} tok/s
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Interactive Runtime Controls */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 bg-card border border-border rounded-lg p-5">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label className="text-xs text-muted-foreground">Active Context Window</Label>
            <span className="tabular-num text-xs text-primary font-medium">
              {contextTokens.toLocaleString()} tokens
            </span>
          </div>
          <Slider
            value={[contextTokens]}
            min={256}
            max={Math.max(4096, Math.min(arch.maxPositionEmbeddings, 131072))}
            step={256}
            onValueChange={(v) => setContextTokens(Array.isArray(v) ? v[0] : v)}
          />
        </div>

        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label className="text-xs text-muted-foreground">Concurrent Batch Size</Label>
            <span className="tabular-num text-xs text-primary font-medium">
              {batchSize} {batchSize === 1 ? 'stream' : 'streams'}
            </span>
          </div>
          <Slider
            value={[batchSize]}
            min={1}
            max={32}
            step={1}
            onValueChange={(v) => setBatchSize(Array.isArray(v) ? v[0] : v)}
          />
        </div>
      </div>

      {/* Quantization Comparison Matrix */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
          <span className="text-xs font-semibold text-foreground">
            Quantization Comparison Matrix
          </span>
          <span className="text-xs text-muted-foreground">
            Click any row to apply quantization profile
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="text-left font-medium py-2.5 px-4">Profile</th>
                <th className="text-right font-medium py-2.5 px-4">Weights</th>
                <th className="text-right font-medium py-2.5 px-4">KV / State Cache</th>
                <th className="text-right font-medium py-2.5 px-4">Activations + Overhead</th>
                <th className="text-right font-medium py-2.5 px-4">Total Unified RAM / VRAM</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {profiles.map((row) => {
                const isActive = row.quantization === arch.exportConfig.quantization;
                return (
                  <tr
                    key={row.quantization}
                    onClick={() => onSelectQuantization(row.quantization)}
                    className={`cursor-pointer transition-colors ${
                      isActive ? 'bg-primary/10 text-foreground' : 'hover:bg-secondary/50'
                    }`}
                  >
                    <td className="py-2.5 px-4 font-mono font-medium">
                      {row.quantization}
                      {isActive && (
                        <span className="ml-2 font-sans text-[11px] text-primary">Selected</span>
                      )}
                      {row.inM5SweetSpot && (
                        <span className="ml-2 font-sans text-[11px] text-emerald-400">
                          10–15 GB M5 Target
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num">
                      {formatBytes(row.weightsBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                      {formatBytes(row.kvCacheBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num text-muted-foreground">
                      {formatBytes(row.activationsBytes + row.overheadBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right tabular-num font-semibold">
                      {formatBytes(row.totalBytes)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Apple Silicon M5 & GPU Hardware Compatibility Table */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
          <span className="text-xs font-semibold text-foreground">
            Apple Silicon M5 & GPU Target Fit ({activeProfile.quantization})
          </span>
          <span className="text-xs text-muted-foreground tabular-num">
            Total required: {formatBytes(activeProfile.totalBytes)}
          </span>
        </div>

        <div className="divide-y divide-border/60">
          {HARDWARE_PROFILES.map((hw) => {
            const vramBytes = hw.vramGB * 1024 * 1024 * 1024;
            const utilization = Math.min(100, (activeProfile.totalBytes / vramBytes) * 100);
            const fits = activeProfile.totalBytes <= vramBytes;
            const estTokPerSec = estimateHardwareTokPerSec(arch, activeProfile, hw);

            return (
              <div
                key={hw.name}
                className="px-4 py-3 grid grid-cols-1 md:grid-cols-[1.4fr_1fr_115px_80px] gap-3 items-center text-xs"
              >
                <div>
                  <div className="font-medium text-foreground">{hw.name}</div>
                  <div className="text-[11px] text-muted-foreground">
                    {hw.tier} · {hw.vramGB} GB budget · {hw.bandwidthGBs} GB/s
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="h-1.5 w-full bg-secondary rounded-full overflow-hidden">
                    <div
                      className={`h-full ${
                        !fits
                          ? 'bg-red-500'
                          : utilization > 82
                            ? 'bg-amber-500'
                            : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.max(2, utilization)}%` }}
                    />
                  </div>
                  <div className="text-[11px] text-muted-foreground tabular-num">
                    {utilization.toFixed(1)}% memory budget
                  </div>
                </div>
                <div className="text-right tabular-num text-foreground">
                  ~{estTokPerSec >= 100 ? Math.round(estTokPerSec) : estTokPerSec.toFixed(1)} tok/s
                </div>
                <div
                  className={`text-right font-medium ${
                    fits ? 'text-emerald-400' : 'text-red-400'
                  }`}
                >
                  {fits ? 'Fits' : 'Exceeds'}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
