import React, { useMemo } from 'react';
import { GitFork, ArrowDown, Layers, Repeat } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { ArchitectureAudit, ModelArchitecture, TensorDescriptor } from '@/lib/forge/types';
import { getEffectiveFamilyName, getEffectiveHeadDim, getKVDim } from '@/lib/forge/generator';
import { formatBytes, formatParams } from '@/lib/forge/memory';

interface TopologyViewProps {
  arch: ModelArchitecture;
  descriptors: TensorDescriptor[];
  audit: ArchitectureAudit;
  onForkToCustom: () => void;
  onOpenArchitect: () => void;
}

interface PipelineStage {
  id: string;
  label: string;
  layerType: string;
  tensors: TensorDescriptor[];
  totalParams: number;
  connection?: string;
  activation?: string;
}

function classifyStage(name: string): 'input' | 'block' | 'output' {
  if (/embed|wte|wpe|persistent_memory/i.test(name)) return 'input';
  if (/(^|\.)(layers|h|layer|blocks)\.\d+\./.test(name)) return 'block';
  return 'output';
}

function extractLayerZeroTensors(descriptors: TensorDescriptor[]): TensorDescriptor[] {
  return descriptors.filter((d) => {
    const match = d.name.match(/(?:layers|h|layer|blocks)\.(\d+)\./);
    return match ? match[1] === '0' : false;
  });
}

export function TopologyView({
  arch,
  descriptors,
  audit,
  onForkToCustom,
  onOpenArchitect,
}: TopologyViewProps) {
  const familyName = getEffectiveFamilyName(arch);
  const headDim = getEffectiveHeadDim(arch);
  const kvDim = getKVDim(arch);

  const { inputTensors, blockStages, outputTensors } = useMemo(() => {
    const inputs = descriptors.filter((d) => classifyStage(d.name) === 'input');
    const outputs = descriptors.filter((d) => classifyStage(d.name) === 'output');
    const layer0 = extractLayerZeroTensors(descriptors);

    // Group layer 0 tensors into readable logical sub-stages
    const groups: PipelineStage[] = [];
    const seen = new Map<string, PipelineStage>();

    for (const t of layer0) {
      let groupKey: string = t.layerType;
      let label = t.layerType.toUpperCase();

      if (/input_layernorm|ln_1|\.norm\.|ln1/i.test(t.name)) {
        groupKey = 'pre_norm';
        label = arch.normType === 'layernorm' ? 'Pre-LayerNorm' : 'Pre-RMSNorm';
      } else if (/q_norm|k_norm/i.test(t.name)) {
        groupKey = 'attn_block';
        label = 'Attention + QK-Norm';
      } else if (t.layerType === 'attention') {
        groupKey = 'attn_block';
        label =
          arch.architecture === 'deepseek-mla'
            ? 'Multi-Head Latent Attention (MLA)'
            : arch.useQKNorm || arch.architecture === 'qwen3'
              ? 'Grouped-Query Attention + QK-Norm'
              : arch.numKVHeads && arch.numKVHeads < arch.numHeads
                ? `Grouped-Query Attention (${arch.numHeads}Q / ${arch.numKVHeads}KV)`
                : `Multi-Head Attention (${arch.numHeads} Heads)`;
      } else if (t.layerType === 'deltanet') {
        groupKey = 'deltanet_mixer';
        label = `Gated DeltaNet Linear Attention (${arch.hybridRatio ?? 3}:1 Hybrid)`;
      } else if (t.layerType === 'ssm' || t.layerType === 'conv1d') {
        groupKey = 'ssm_mixer';
        label = 'Selective State-Space / Conv1D Mixer';
      } else if (t.layerType === 'memory') {
        groupKey = 'neural_memory';
        label = 'Neural Memory Gate';
      } else if (/post_attention_layernorm|ln_2|ln2/i.test(t.name)) {
        groupKey = 'post_norm';
        label = arch.normType === 'layernorm' ? 'Post-LayerNorm' : 'Post-RMSNorm';
      } else if (t.layerType === 'router') {
        groupKey = 'moe_router';
        label = `Sparse Router (${arch.numExperts || 4} experts, top-${arch.expertsPerToken || 2})`;
      } else if (t.layerType === 'moe') {
        groupKey = 'moe_experts';
        label = `Routed MoE Experts (${arch.numExperts || 4}x)`;
      } else if (t.layerType === 'mlp') {
        groupKey = 'mlp_block';
        label = `Feed-Forward MLP (${(t.activation || arch.activation || 'swiglu').toUpperCase()})`;
      } else {
        groupKey = `${t.layerType}_${t.name}`;
        label = t.name.replace(/^.*\.layers\.0\./, '');
      }

      if (!seen.has(groupKey)) {
        const stage: PipelineStage = {
          id: groupKey,
          label,
          layerType: t.layerType,
          tensors: [],
          totalParams: 0,
          connection: t.connection,
          activation: t.activation && t.activation !== 'none' ? t.activation : undefined,
        };
        seen.set(groupKey, stage);
        groups.push(stage);
      }

      const stage = seen.get(groupKey)!;
      stage.tensors.push(t);
      stage.totalParams += t.elementCount;
      if (t.activation && t.activation !== 'none') stage.activation = t.activation;
      if (t.connection && t.connection !== 'sequential') stage.connection = t.connection;
    }

    return { inputTensors: inputs, blockStages: groups, outputTensors: outputs };
  }, [descriptors, arch]);

  const breakdownItems = [
    { label: 'Embeddings', value: audit.breakdown.embeddings, color: 'bg-blue-500' },
    { label: 'Attention / Mixer', value: audit.breakdown.attention, color: 'bg-sky-400' },
    { label: 'MLP / MoE', value: audit.breakdown.mlp, color: 'bg-indigo-400' },
    { label: 'Norms', value: audit.breakdown.norms, color: 'bg-slate-400' },
    { label: 'Head / MTP / Other', value: audit.breakdown.other, color: 'bg-teal-400' },
  ].filter((item) => item.value > 0);

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-6 space-y-6">
      {/* Header summary strip */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-border">
        <div>
          <h1 className="text-lg font-semibold text-foreground tracking-tight">
            {arch.name}
          </h1>
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground mt-1">
            <span>Family: {familyName}</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-num">
              {arch.numLayers} layers
              {(arch.depthLoops || 1) > 1 ? ` (${audit.effectiveVirtualLayers}L virtual)` : ''}
            </span>
            <span aria-hidden="true">·</span>
            <span className="tabular-num">d_model {arch.hiddenSize}</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-num">head_dim {headDim}</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-num">kv_dim {kvDim}</span>
            {arch.mtpHeads && arch.mtpHeads > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span className="tabular-num text-primary">{arch.mtpHeads} MTP heads</span>
              </>
            )}
            <span aria-hidden="true">·</span>
            <span>Pos: {(arch.positionalEncoding || 'rope').toUpperCase()}</span>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {arch.architecture !== 'custom' ? (
            <Button
              variant="outline"
              size="sm"
              onClick={onForkToCustom}
              className="h-8 text-xs whitespace-nowrap"
            >
              <GitFork className="w-3.5 h-3.5 mr-1.5" />
              Fork to Custom Blueprint
            </Button>
          ) : (
            <Button
              variant="outline"
              size="sm"
              onClick={onOpenArchitect}
              className="h-8 text-xs whitespace-nowrap"
            >
              <Layers className="w-3.5 h-3.5 mr-1.5" />
              Edit Blueprint Layers
            </Button>
          )}
        </div>
      </div>

      {/* Parameter distribution bar */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-foreground">Parameter Distribution</span>
          <span className="text-muted-foreground tabular-num">
            {formatParams(audit.paramCount)} total
            {audit.activeParamCount < audit.paramCount && (
              <> · {formatParams(audit.activeParamCount)} active/token</>
            )}{' '}
            · {formatBytes(audit.estimatedFileBytes)} ({arch.exportConfig.quantization})
          </span>
        </div>
        <div className="h-2.5 w-full rounded-sm overflow-hidden bg-secondary flex">
          {breakdownItems.map((item) => {
            const pct = audit.paramCount > 0 ? (item.value / audit.paramCount) * 100 : 0;
            return (
              <div
                key={item.label}
                style={{ width: `${Math.max(pct, 0.8)}%` }}
                className={`${item.color} h-full`}
                title={`${item.label}: ${formatParams(item.value)} (${pct.toFixed(1)}%)`}
              />
            );
          })}
        </div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted-foreground">
          {breakdownItems.map((item) => {
            const pct = audit.paramCount > 0 ? (item.value / audit.paramCount) * 100 : 0;
            return (
              <div key={item.label} className="flex items-center gap-1.5">
                <span className={`w-2 h-2 rounded-xs ${item.color}`} />
                <span>{item.label}</span>
                <span className="tabular-num text-foreground/80">{pct.toFixed(1)}%</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Interactive Layer Pipeline Graph */}
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-muted-foreground">
            Execution Graph & Tensor Shapes
          </h2>
          <span className="text-xs text-muted-foreground tabular-num">
            {audit.tensorCount} tensors across {arch.numLayers} repeated blocks
          </span>
        </div>

        <div className="bg-card border border-border rounded-lg p-6">
          <div className="max-w-2xl mx-auto flex flex-col items-stretch">
            {/* Input / Embeddings Stage */}
            <div className="border border-border bg-secondary/70 rounded-md p-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-foreground">Input Embeddings</span>
                <span className="text-xs text-muted-foreground tabular-num">
                  vocab {arch.vocabSize.toLocaleString()} → hidden {arch.hiddenSize}
                </span>
              </div>
              <div className="space-y-1">
                {inputTensors.length > 0 ? (
                  inputTensors.map((t) => (
                    <div
                      key={t.name}
                      className="flex items-center justify-between text-xs py-1 border-t border-border/50 first:border-0"
                    >
                      <span className="font-mono text-foreground/90 truncate pr-3">{t.name}</span>
                      <span className="tabular-num text-muted-foreground shrink-0">
                        [{t.shape.join(' × ')}] · {t.dtype}
                      </span>
                    </div>
                  ))
                ) : (
                  <div className="text-xs text-muted-foreground">
                    No standalone input embedding tensors defined.
                  </div>
                )}
              </div>
            </div>

            {/* Connector arrow */}
            <div className="flex justify-center py-2 text-muted-foreground">
              <ArrowDown className="w-4 h-4" />
            </div>

            {/* Repeated Block Enclosure */}
            <div className="border border-primary/40 bg-background/60 rounded-lg p-4 space-y-2.5">
              <div className="flex items-center justify-between pb-2 border-b border-border">
                <div className="flex items-center gap-2 text-xs font-semibold text-primary">
                  <Repeat className="w-3.5 h-3.5" />
                  <span>Transformer / Sequence Block × {arch.numLayers}</span>
                </div>
                <span className="text-xs text-muted-foreground tabular-num">
                  {blockStages.reduce((s, g) => s + g.tensors.length, 0)} tensors / block
                </span>
              </div>

              {blockStages.length === 0 ? (
                <div className="text-xs text-muted-foreground py-4 text-center">
                  No per-layer repeated tensors configured. Add layers with &ldquo;per-layer&rdquo; repeat in the Architect tab.
                </div>
              ) : (
                blockStages.map((stage, idx) => (
                  <div key={stage.id}>
                    <div className="border border-border bg-secondary/50 rounded-md px-3.5 py-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                        <span className="text-xs font-medium text-foreground">{stage.label}</span>
                        <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
                          {stage.activation && <span>act: {stage.activation}</span>}
                          {stage.connection && stage.connection !== 'sequential' && (
                            <>
                              {stage.activation && <span aria-hidden="true">·</span>}
                              <span>flow: {stage.connection}</span>
                            </>
                          )}
                          <span aria-hidden="true">·</span>
                          <span className="tabular-num">{formatParams(stage.totalParams)}/layer</span>
                        </div>
                      </div>

                      <div className="space-y-0.5">
                        {stage.tensors.slice(0, 6).map((t) => (
                          <div
                            key={t.name}
                            className="flex items-center justify-between text-[11px] text-muted-foreground"
                          >
                            <span className="font-mono truncate pr-3">
                              {t.name.replace(/\.0\./, '.{i}.')}
                            </span>
                            <span className="tabular-num shrink-0">
                              [{t.shape.join(' × ')}] · {t.dtype}
                            </span>
                          </div>
                        ))}
                        {stage.tensors.length > 6 && (
                          <div className="text-[11px] text-muted-foreground pt-1">
                            + {stage.tensors.length - 6} more tensors in this stage (e.g. routed experts)
                          </div>
                        )}
                      </div>
                    </div>
                    {idx < blockStages.length - 1 && (
                      <div className="flex justify-center py-1 text-border">
                        <ArrowDown className="w-3.5 h-3.5" />
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>

            {/* Connector arrow */}
            <div className="flex justify-center py-2 text-muted-foreground">
              <ArrowDown className="w-4 h-4" />
            </div>

            {/* Output Head Stage */}
            <div className="border border-border bg-secondary/70 rounded-md p-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-foreground">Final Normalization & Output Head</span>
                <span className="text-xs text-muted-foreground">
                  {arch.tieWordEmbeddings ? 'Tied to embed_tokens' : 'Independent lm_head'}
                </span>
              </div>
              <div className="space-y-1">
                {outputTensors.length > 0 ? (
                  outputTensors.map((t) => (
                    <div
                      key={t.name}
                      className="flex items-center justify-between text-xs py-1 border-t border-border/50 first:border-0"
                    >
                      <span className="font-mono text-foreground/90 truncate pr-3">{t.name}</span>
                      <span className="tabular-num text-muted-foreground shrink-0">
                        [{t.shape.join(' × ')}] · {t.dtype}
                      </span>
                    </div>
                  ))
                ) : (
                  <div className="text-xs text-muted-foreground">
                    Output weights tied directly to input embedding matrix.
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
