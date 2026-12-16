import {
  ArchitectureAudit,
  LayerDefinition,
  ModelArchitecture,
  QuantizationType,
} from './types';
import {
  auditArchitecture,
  convertArchitectureToBlueprint,
  getEffectiveFamilyName,
  getEffectiveHeadDim,
  resolveSymbolicShape,
} from './generator';
import {
  estimateHardwareTokPerSec,
  estimateMemoryProfile,
  estimateTrainingMemory,
  HARDWARE_PROFILES,
} from './memory';

export interface ScalarSpecDiff {
  key: string;
  label: string;
  valueA: string;
  valueB: string;
  numericDelta?: number;
  changed: boolean;
}

export type LayerDiffStatus = 'added' | 'removed' | 'modified' | 'unchanged';

export interface LayerRuleDiffEntry {
  name: string;
  status: LayerDiffStatus;
  layerA?: LayerDefinition;
  layerB?: LayerDefinition;
  resolvedShapeA?: number[];
  resolvedShapeB?: number[];
  changedFields: string[];
}

export interface MemoryDiffRow {
  quantization: QuantizationType;
  weightsA: number;
  weightsB: number;
  weightsDelta: number;
  kv32kA: number;
  kv32kB: number;
  kv32kDelta: number;
  totalA: number;
  totalB: number;
  totalDelta: number;
  m5TokPerSecA: number;
  m5TokPerSecB: number;
}

export interface ArchitectureComparisonReport {
  archA: ModelArchitecture;
  archB: ModelArchitecture;
  auditA: ArchitectureAudit;
  auditB: ArchitectureAudit;
  paramDelta: number;
  paramDeltaPct: number;
  activeParamDelta: number;
  activeParamDeltaPct: number;
  tensorCountDelta: number;
  fileBytesDelta: number;
  virtualLayersDelta: number;
  breakdownDiff: Array<{
    category: string;
    a: number;
    b: number;
    delta: number;
    deltaPct: number;
  }>;
  specDiffs: ScalarSpecDiff[];
  layerDiffs: LayerRuleDiffEntry[];
  layerSummary: {
    added: number;
    removed: number;
    modified: number;
    unchanged: number;
  };
  memoryDiffs: MemoryDiffRow[];
  m5TrainingQlora4PeakA: number;
  m5TrainingQlora4PeakB: number;
}

function pctChange(a: number, b: number): number {
  if (a === 0) return b === 0 ? 0 : 100;
  return ((b - a) / a) * 100;
}

function effectiveLayers(arch: ModelArchitecture): LayerDefinition[] {
  if (arch.architecture === 'custom' && arch.blueprint?.layers?.length) {
    return arch.blueprint.layers;
  }
  return convertArchitectureToBlueprint(arch).layers;
}

/**
 * Computes a complete side-by-side comparison between two ModelArchitectures:
 * parameter count deltas, breakdown deltas, hyperparameter spec diffs, layer rule changes,
 * and memory/M5 training footprint differences.
 */
export function compareArchitectures(
  archA: ModelArchitecture,
  archB: ModelArchitecture
): ArchitectureComparisonReport {
  const auditA = auditArchitecture(archA);
  const auditB = auditArchitecture(archB);

  const paramDelta = auditB.paramCount - auditA.paramCount;
  const activeParamDelta = auditB.activeParamCount - auditA.activeParamCount;

  const breakdownDiff = [
    { category: 'Embeddings & LM Head', a: auditA.breakdown.embeddings, b: auditB.breakdown.embeddings },
    { category: 'Attention / DeltaNet / MLA', a: auditA.breakdown.attention, b: auditB.breakdown.attention },
    { category: 'MLP / MoE Experts', a: auditA.breakdown.mlp, b: auditB.breakdown.mlp },
    { category: 'Normalizations (RMS / QK)', a: auditA.breakdown.norms, b: auditB.breakdown.norms },
    { category: 'Other / MTP / Memory', a: auditA.breakdown.other, b: auditB.breakdown.other },
  ].map((row) => ({
    ...row,
    delta: row.b - row.a,
    deltaPct: pctChange(row.a, row.b),
  }));

  const kvA = archA.numKVHeads || archA.numHeads;
  const kvB = archB.numKVHeads || archB.numHeads;
  const headDimA = getEffectiveHeadDim(archA);
  const headDimB = getEffectiveHeadDim(archB);

  const specRows: Array<{
    key: string;
    label: string;
    a: string | number | boolean;
    b: string | number | boolean;
    numA?: number;
    numB?: number;
  }> = [
    { key: 'family', label: 'Architecture Family', a: getEffectiveFamilyName(archA), b: getEffectiveFamilyName(archB) },
    { key: 'hiddenSize', label: 'Hidden Size (d_model)', a: archA.hiddenSize, b: archB.hiddenSize, numA: archA.hiddenSize, numB: archB.hiddenSize },
    { key: 'numLayers', label: 'Physical Layers', a: archA.numLayers, b: archB.numLayers, numA: archA.numLayers, numB: archB.numLayers },
    { key: 'depthLoops', label: 'Recursive Depth Loops', a: `${archA.depthLoops ?? 1}×`, b: `${archB.depthLoops ?? 1}×`, numA: archA.depthLoops ?? 1, numB: archB.depthLoops ?? 1 },
    { key: 'intermediateSize', label: 'Intermediate Size (FFN)', a: archA.intermediateSize, b: archB.intermediateSize, numA: archA.intermediateSize, numB: archB.intermediateSize },
    { key: 'numHeads', label: 'Query Heads', a: archA.numHeads, b: archB.numHeads, numA: archA.numHeads, numB: archB.numHeads },
    { key: 'numKVHeads', label: 'KV Heads (GQA)', a: kvA, b: kvB, numA: kvA, numB: kvB },
    { key: 'headDim', label: 'Effective Head Dim', a: headDimA, b: headDimB, numA: headDimA, numB: headDimB },
    { key: 'vocabSize', label: 'Vocabulary Size', a: archA.vocabSize.toLocaleString(), b: archB.vocabSize.toLocaleString(), numA: archA.vocabSize, numB: archB.vocabSize },
    { key: 'context', label: 'Max Context Window', a: archA.maxPositionEmbeddings.toLocaleString(), b: archB.maxPositionEmbeddings.toLocaleString(), numA: archA.maxPositionEmbeddings, numB: archB.maxPositionEmbeddings },
    { key: 'numExperts', label: 'MoE Routed Experts', a: archA.numExperts || 0, b: archB.numExperts || 0, numA: archA.numExperts || 0, numB: archB.numExperts || 0 },
    { key: 'expertsPerToken', label: 'Active Experts (Top-K)', a: archA.numExperts ? (archA.expertsPerToken || 2) : 0, b: archB.numExperts ? (archB.expertsPerToken || 2) : 0 },
    { key: 'numSharedExperts', label: 'Shared Experts', a: archA.numSharedExperts || 0, b: archB.numSharedExperts || 0, numA: archA.numSharedExperts || 0, numB: archB.numSharedExperts || 0 },
    { key: 'hybridRatio', label: 'DeltaNet : GQA Ratio', a: archA.architecture === 'hybrid-deltanet' ? `${archA.hybridRatio ?? 3}:1` : '—', b: archB.architecture === 'hybrid-deltanet' ? `${archB.hybridRatio ?? 3}:1` : '—' },
    { key: 'mtpHeads', label: 'MTP Speculative Heads', a: archA.mtpHeads || 0, b: archB.mtpHeads || 0, numA: archA.mtpHeads || 0, numB: archB.mtpHeads || 0 },
    { key: 'kvLoraRank', label: 'MLA KV LoRA Rank', a: archA.architecture === 'deepseek-mla' ? (archA.kvLoraRank || 64) : '—', b: archB.architecture === 'deepseek-mla' ? (archB.kvLoraRank || 64) : '—' },
    { key: 'qkNorm', label: 'Per-Head QK-Norm', a: archA.useQKNorm ? 'Enabled' : 'Off', b: archB.useQKNorm ? 'Enabled' : 'Off' },
    { key: 'attnBias', label: 'Attention QKV Bias', a: archA.attentionBias ? 'Enabled' : 'Off', b: archB.attentionBias ? 'Enabled' : 'Off' },
    { key: 'tieEmbed', label: 'Tie Word Embeddings', a: archA.tieWordEmbeddings ? 'Tied' : 'Untied', b: archB.tieWordEmbeddings ? 'Tied' : 'Untied' },
    { key: 'ropeTheta', label: 'RoPE Base Frequency', a: (archA.ropeTheta ?? 10000).toLocaleString(), b: (archB.ropeTheta ?? 10000).toLocaleString() },
    { key: 'quant', label: 'Default Quantization', a: archA.exportConfig.quantization, b: archB.exportConfig.quantization },
  ];

  const specDiffs: ScalarSpecDiff[] = specRows.map((r) => {
    const valA = String(r.a);
    const valB = String(r.b);
    return {
      key: r.key,
      label: r.label,
      valueA: valA,
      valueB: valB,
      numericDelta: r.numA !== undefined && r.numB !== undefined ? r.numB - r.numA : undefined,
      changed: valA !== valB,
    };
  });

  // Layer rule diff aligned by canonical rule name
  const layersA = effectiveLayers(archA);
  const layersB = effectiveLayers(archB);
  const mapA = new Map<string, LayerDefinition>();
  const mapB = new Map<string, LayerDefinition>();
  for (const l of layersA) mapA.set(l.name, l);
  for (const l of layersB) mapB.set(l.name, l);

  const orderedNames: string[] = [];
  for (const l of layersA) {
    if (!orderedNames.includes(l.name)) orderedNames.push(l.name);
  }
  for (const l of layersB) {
    if (!orderedNames.includes(l.name)) orderedNames.push(l.name);
  }

  const layerDiffs: LayerRuleDiffEntry[] = orderedNames.map((name) => {
    const la = mapA.get(name);
    const lb = mapB.get(name);
    const shapeA = la ? resolveSymbolicShape(la.shape, archA) : undefined;
    const shapeB = lb ? resolveSymbolicShape(lb.shape, archB) : undefined;

    if (!la && lb) {
      return { name, status: 'added', layerB: lb, resolvedShapeB: shapeB, changedFields: ['added'] };
    }
    if (la && !lb) {
      return { name, status: 'removed', layerA: la, resolvedShapeA: shapeA, changedFields: ['removed'] };
    }

    const changedFields: string[] = [];
    if (la!.type !== lb!.type) changedFields.push('type');
    if (la!.shape.join(',') !== lb!.shape.join(',') || shapeA!.join(',') !== shapeB!.join(',')) {
      changedFields.push('shape');
    }
    if ((la!.repeat || 'once') !== (lb!.repeat || 'once')) changedFields.push('repeat');
    if ((la!.activation || 'none') !== (lb!.activation || 'none')) changedFields.push('activation');
    if ((la!.connection || 'sequential') !== (lb!.connection || 'sequential')) changedFields.push('connection');
    if (Boolean(la!.quantizable) !== Boolean(lb!.quantizable)) changedFields.push('quantizable');

    return {
      name,
      status: changedFields.length > 0 ? 'modified' : 'unchanged',
      layerA: la,
      layerB: lb,
      resolvedShapeA: shapeA,
      resolvedShapeB: shapeB,
      changedFields,
    };
  });

  const layerSummary = {
    added: layerDiffs.filter((d) => d.status === 'added').length,
    removed: layerDiffs.filter((d) => d.status === 'removed').length,
    modified: layerDiffs.filter((d) => d.status === 'modified').length,
    unchanged: layerDiffs.filter((d) => d.status === 'unchanged').length,
  };

  // Memory & M5 speed comparison across key GGUF/FP formats
  const m5ProHw = HARDWARE_PROFILES.find((h) => h.name.includes('M5 Pro 48GB')) || HARDWARE_PROFILES[0];
  const compareQuants: QuantizationType[] = ['Q4_K_M', 'IQ4_NL', 'Q8_0', 'BF16'];
  const memoryDiffs: MemoryDiffRow[] = compareQuants.map((q) => {
    const pA = estimateMemoryProfile(archA, q, 32768, 1, 2);
    const pB = estimateMemoryProfile(archB, q, 32768, 1, 2);
    return {
      quantization: q,
      weightsA: pA.weightsBytes,
      weightsB: pB.weightsBytes,
      weightsDelta: pB.weightsBytes - pA.weightsBytes,
      kv32kA: pA.kvCacheBytes,
      kv32kB: pB.kvCacheBytes,
      kv32kDelta: pB.kvCacheBytes - pA.kvCacheBytes,
      totalA: pA.totalBytes,
      totalB: pB.totalBytes,
      totalDelta: pB.totalBytes - pA.totalBytes,
      m5TokPerSecA: estimateHardwareTokPerSec(archA, pA, m5ProHw),
      m5TokPerSecB: estimateHardwareTokPerSec(archB, pB, m5ProHw),
    };
  });

  const trainA = estimateTrainingMemory(archA, {
    method: 'qlora-4bit',
    seqLen: 2048,
    batchSize: 1,
    loraRank: 16,
    numTrainLayers: Math.min(16, archA.numLayers),
    gradCheckpoint: true,
  });
  const trainB = estimateTrainingMemory(archB, {
    method: 'qlora-4bit',
    seqLen: 2048,
    batchSize: 1,
    loraRank: 16,
    numTrainLayers: Math.min(16, archB.numLayers),
    gradCheckpoint: true,
  });

  return {
    archA,
    archB,
    auditA,
    auditB,
    paramDelta,
    paramDeltaPct: pctChange(auditA.paramCount, auditB.paramCount),
    activeParamDelta,
    activeParamDeltaPct: pctChange(auditA.activeParamCount, auditB.activeParamCount),
    tensorCountDelta: auditB.tensorCount - auditA.tensorCount,
    fileBytesDelta: auditB.estimatedFileBytes - auditA.estimatedFileBytes,
    virtualLayersDelta: auditB.effectiveVirtualLayers - auditA.effectiveVirtualLayers,
    breakdownDiff,
    specDiffs,
    layerDiffs,
    layerSummary,
    memoryDiffs,
    m5TrainingQlora4PeakA: trainA.totalPeakGB,
    m5TrainingQlora4PeakB: trainB.totalPeakGB,
  };
}
