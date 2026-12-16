import React, { useMemo, useState } from 'react';
import { Search, Layers } from 'lucide-react';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { TensorDescriptor, TensorInfo } from '@/lib/forge/types';
import { formatBytes, formatParams } from '@/lib/forge/memory';

interface TensorExplorerProps {
  descriptors: TensorDescriptor[];
  generatedTensors: TensorInfo[] | null;
  onBuildTensors: () => void;
  isForging: boolean;
}

export function TensorExplorer({
  descriptors,
  generatedTensors,
  onBuildTensors,
  isForging,
}: TensorExplorerProps) {
  const [query, setQuery] = useState('');
  const [typeFilter, setTypeFilter] = useState<string>('all');
  const [selectedName, setSelectedName] = useState<string | null>(null);

  const tensorMap = useMemo(() => {
    const map = new Map<string, TensorInfo>();
    if (generatedTensors) {
      for (const t of generatedTensors) map.set(t.name, t);
    }
    return map;
  }, [generatedTensors]);

  const availableTypes = useMemo(() => {
    const set = new Set<string>();
    for (const d of descriptors) set.add(d.layerType);
    return ['all', ...Array.from(set)];
  }, [descriptors]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return descriptors.filter((d) => {
      if (typeFilter !== 'all' && d.layerType !== typeFilter) return false;
      if (q && !d.name.toLowerCase().includes(q) && !d.dtype.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [descriptors, query, typeFilter]);

  const selectedDescriptor = useMemo(() => {
    if (selectedName) {
      return descriptors.find((d) => d.name === selectedName) || filtered[0] || null;
    }
    return filtered[0] || null;
  }, [selectedName, descriptors, filtered]);

  const selectedBuilt = selectedDescriptor ? tensorMap.get(selectedDescriptor.name) : undefined;

  return (
    <div className="h-full flex flex-col overflow-hidden p-6 gap-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="relative flex-1 min-w-[220px] max-w-md">
          <Search className="w-3.5 h-3.5 text-muted-foreground absolute left-3 top-1/2 -translate-y-1/2" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter tensors by name or dtype..."
            className="pl-8 h-9 text-xs bg-secondary border-border"
          />
        </div>

        <div className="flex items-center gap-1 p-1 bg-secondary rounded-md border border-border overflow-x-auto">
          {availableTypes.map((type) => (
            <button
              key={type}
              type="button"
              onClick={() => setTypeFilter(type)}
              className={`px-2.5 py-1 text-xs rounded-sm transition-colors whitespace-nowrap shrink-0 ${
                typeFilter === type
                  ? 'bg-accent text-foreground font-medium'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              {type === 'all' ? 'All' : type}
            </button>
          ))}
        </div>
      </div>

      {/* Main Split: High-density table + Right Inspector */}
      <div className="flex-1 grid grid-cols-1 xl:grid-cols-[1fr_290px] gap-4 min-h-0">
        <div className="border border-border rounded-lg bg-card flex flex-col min-h-0 overflow-hidden">
          <div className="grid grid-cols-[1fr_110px_68px_84px] gap-3 px-4 py-2.5 border-b border-border text-xs font-medium text-muted-foreground bg-secondary/50 shrink-0">
            <span>Tensor Name</span>
            <span className="text-right">Shape</span>
            <span className="text-right">Dtype</span>
            <span className="text-right">Size</span>
          </div>

          <div className="flex-1 overflow-y-auto custom-scrollbar divide-y divide-border/60">
            {filtered.length === 0 ? (
              <div className="py-12 text-center text-xs text-muted-foreground">
                No tensors match &ldquo;{query}&rdquo;.
              </div>
            ) : (
              filtered.map((desc) => {
                const built = tensorMap.get(desc.name);
                const isSelected = selectedDescriptor?.name === desc.name;
                return (
                  <button
                    key={desc.name}
                    type="button"
                    onClick={() => setSelectedName(desc.name)}
                    className={`w-full text-left grid grid-cols-[1fr_110px_68px_84px] gap-3 px-4 py-2.5 text-xs items-center transition-colors ${
                      isSelected ? 'bg-accent/80 text-foreground' : 'hover:bg-secondary/50 text-foreground/90'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="font-mono truncate">{desc.name}</div>
                      <div className="text-[11px] text-muted-foreground flex items-center gap-1.5 mt-0.5">
                        <span>{desc.layerType}</span>
                        {desc.activation && desc.activation !== 'none' && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{desc.activation}</span>
                          </>
                        )}
                        <span aria-hidden="true">·</span>
                        <span>{built ? 'Allocated' : 'Planned'}</span>
                      </div>
                    </div>
                    <span className="tabular-num text-right text-muted-foreground truncate">
                      [{desc.shape.join('×')}]
                    </span>
                    <span className="tabular-num text-right text-primary font-medium">
                      {built ? built.dtype : desc.dtype}
                    </span>
                    <span className="tabular-num text-right text-muted-foreground">
                      {formatBytes(built ? built.byteLength : desc.estimatedBytes)}
                    </span>
                  </button>
                );
              })
            )}
          </div>

          <div className="px-4 py-2 border-t border-border bg-secondary/40 flex items-center justify-between text-xs text-muted-foreground shrink-0">
            <span className="tabular-num">
              Showing {filtered.length} of {descriptors.length} tensors
            </span>
            <span className="tabular-num">
              Total: {formatParams(filtered.reduce((s, d) => s + d.elementCount, 0))} params
            </span>
          </div>
        </div>

        {/* Selected Tensor Inspector */}
        <div className="border border-border rounded-lg bg-card p-4 flex flex-col justify-between overflow-y-auto custom-scrollbar">
          {selectedDescriptor ? (
            <div className="space-y-4">
              <div>
                <div className="text-xs font-medium text-muted-foreground mb-1">Selected Tensor</div>
                <div className="font-mono text-xs text-foreground break-all">
                  {selectedDescriptor.name}
                </div>
              </div>

              <div className="divide-y divide-border/60 text-xs">
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">Layer Role</span>
                  <span>{selectedDescriptor.layerType}</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">Dimensions</span>
                  <span className="tabular-num">[{selectedDescriptor.shape.join(', ')}]</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">Parameters</span>
                  <span className="tabular-num">
                    {selectedDescriptor.elementCount.toLocaleString()}
                  </span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">Storage Dtype</span>
                  <span className="tabular-num text-primary">{selectedDescriptor.dtype}</span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">Payload Size</span>
                  <span className="tabular-num">
                    {formatBytes(selectedBuilt ? selectedBuilt.byteLength : selectedDescriptor.estimatedBytes)}
                  </span>
                </div>
                <div className="flex justify-between py-2">
                  <span className="text-muted-foreground">Quantizable</span>
                  <span>{selectedDescriptor.quantizable ? 'Yes' : 'Kept in F32'}</span>
                </div>
              </div>

              {selectedBuilt?.stats ? (
                <div className="pt-2 border-t border-border space-y-3">
                  <div className="text-xs font-medium text-foreground">
                    Weight Distribution (Pre-Quant)
                  </div>
                  <div className="h-20 flex items-end gap-1 pt-2 bg-secondary/60 rounded-md px-2 pb-1.5">
                    {(() => {
                      const maxBin = Math.max(1, ...selectedBuilt.stats.histogram);
                      return selectedBuilt.stats.histogram.map((count, i) => (
                        <div
                          key={i}
                          className="flex-1 bg-primary/80 rounded-t-xs"
                          style={{ height: `${Math.max(4, (count / maxBin) * 100)}%` }}
                          title={`Bin ${i + 1}: ${count} samples`}
                        />
                      ));
                    })()}
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="bg-secondary/50 rounded-sm p-2">
                      <div className="text-muted-foreground">Mean</div>
                      <div className="tabular-num text-foreground">
                        {selectedBuilt.stats.mean.toFixed(5)}
                      </div>
                    </div>
                    <div className="bg-secondary/50 rounded-sm p-2">
                      <div className="text-muted-foreground">Std Dev</div>
                      <div className="tabular-num text-foreground">
                        {selectedBuilt.stats.std.toFixed(5)}
                      </div>
                    </div>
                    <div className="bg-secondary/50 rounded-sm p-2">
                      <div className="text-muted-foreground">Min</div>
                      <div className="tabular-num text-foreground">
                        {selectedBuilt.stats.min.toFixed(4)}
                      </div>
                    </div>
                    <div className="bg-secondary/50 rounded-sm p-2">
                      <div className="text-muted-foreground">Max</div>
                      <div className="tabular-num text-foreground">
                        {selectedBuilt.stats.max.toFixed(4)}
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="pt-3 border-t border-border space-y-3">
                  <p className="text-xs text-muted-foreground">
                    Build tensors to inspect actual weight histograms, standard deviation, and binary offsets.
                  </p>
                  <Button
                    size="sm"
                    onClick={onBuildTensors}
                    disabled={isForging}
                    className="w-full h-8 text-xs"
                  >
                    <Layers className="w-3.5 h-3.5 mr-1.5" />
                    {isForging ? 'Building...' : 'Build Tensors'}
                  </Button>
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-muted-foreground">Select a tensor to inspect details.</div>
          )}
        </div>
      </div>
    </div>
  );
}
