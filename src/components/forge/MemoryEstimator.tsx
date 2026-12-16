import React, { useMemo, useState } from 'react';
import { Slider } from '@/components/ui/slider';
import { Label } from '@/components/ui/label';
import { ModelArchitecture, QuantizationType } from '@/lib/forge/types';
import {
  estimateMemoryProfile,
  formatBytes,
  HARDWARE_PROFILES,
} from '@/lib/forge/memory';

interface MemoryEstimatorProps {
  arch: ModelArchitecture;
  onSelectQuantization: (q: QuantizationType) => void;
}

const QUANT_LIST: QuantizationType[] = ['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0', 'Q4_K_M'];

export function MemoryEstimator({ arch, onSelectQuantization }: MemoryEstimatorProps) {
  const [contextTokens, setContextTokens] = useState(
    Math.min(arch.maxPositionEmbeddings, 4096)
  );
  const [batchSize, setBatchSize] = useState(1);
  const [kvPrecision, setKvPrecision] = useState<number>(2); // 2 = FP16, 1 = Q8

  const profiles = useMemo(() => {
    return QUANT_LIST.map((q) =>
      estimateMemoryProfile(arch, q, contextTokens, batchSize, kvPrecision)
    );
  }, [arch, contextTokens, batchSize, kvPrecision]);

  const activeProfile =
    profiles.find((p) => p.quantization === arch.exportConfig.quantization) || profiles[0];

  const kvModeLabel =
    arch.architecture === 'mamba'
      ? 'O(1) Recurrent SSM State'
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
            Memory & Inference Footprint
          </h1>
          <p className="text-xs text-muted-foreground mt-1">
            {kvModeLabel} · {(activeProfile.flopsPerToken / 1e9).toFixed(3)} GFLOPs/token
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
            max={Math.max(4096, Math.min(arch.maxPositionEmbeddings, 65536))}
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
                <th className="text-right font-medium py-2.5 px-4">Total VRAM</th>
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

      {/* Hardware Compatibility Table */}
      <div className="border border-border rounded-lg bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-secondary/40 flex items-center justify-between">
          <span className="text-xs font-semibold text-foreground">
            Hardware Target Fit ({activeProfile.quantization})
          </span>
          <span className="text-xs text-muted-foreground tabular-num">
            Estimated total: {formatBytes(activeProfile.totalBytes)}
          </span>
        </div>

        <div className="divide-y divide-border/60">
          {HARDWARE_PROFILES.map((hw) => {
            const vramBytes = hw.vramGB * 1024 * 1024 * 1024;
            const utilization = Math.min(100, (activeProfile.totalBytes / vramBytes) * 100);
            const fits = activeProfile.totalBytes <= vramBytes;
            // Theoretical memory-bandwidth-bound decode speed (bytes/sec / weightsBytes)
            const estTokPerSec =
              activeProfile.weightsBytes > 0
                ? Math.min(
                    9999,
                    (hw.bandwidthGBs * 1e9 * 0.72) / Math.max(1, activeProfile.weightsBytes)
                  )
                : 0;

            return (
              <div
                key={hw.name}
                className="px-4 py-3 grid grid-cols-1 md:grid-cols-[1.4fr_1fr_110px_90px] gap-3 items-center text-xs"
              >
                <div>
                  <div className="font-medium text-foreground">{hw.name}</div>
                  <div className="text-[11px] text-muted-foreground">
                    {hw.tier} · {hw.vramGB} GB VRAM · {hw.bandwidthGBs} GB/s
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="h-1.5 w-full bg-secondary rounded-full overflow-hidden">
                    <div
                      className={`h-full ${
                        !fits
                          ? 'bg-red-500'
                          : utilization > 80
                            ? 'bg-amber-500'
                            : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.max(2, utilization)}%` }}
                    />
                  </div>
                  <div className="text-[11px] text-muted-foreground tabular-num">
                    {utilization.toFixed(1)}% VRAM used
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
