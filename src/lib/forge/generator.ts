import {
  ArchitectureAudit,
  LayerDefinition,
  ModelArchitecture,
  ModelBlueprint,
  QuantizationType,
  TensorDescriptor,
  TensorInfo,
  ValidationIssue,
} from './types';
import {
  computeTensorStats,
  createSeededRng,
  encodeTensorData,
  estimateQuantizedBytes,
  nextGaussian,
} from './quantize';

export function getEffectiveHeadDim(arch: ModelArchitecture): number {
  if (arch.headDim && arch.headDim > 0) return arch.headDim;
  return Math.max(1, Math.floor(arch.hiddenSize / Math.max(1, arch.numHeads)));
}

export function getQDim(arch: ModelArchitecture): number {
  return Math.max(1, arch.numHeads) * getEffectiveHeadDim(arch);
}

export function getKVDim(arch: ModelArchitecture): number {
  const heads = Math.max(1, arch.numHeads);
  const kvHeads = Math.min(heads, Math.max(1, arch.numKVHeads || heads));
  return kvHeads * getEffectiveHeadDim(arch);
}

export function getEffectiveFamilyName(arch: ModelArchitecture): string {
  if (arch.architecture === 'custom') {
    const customName = arch.blueprint?.customFamilyName?.trim();
    if (customName) return customName.toLowerCase().replace(/[^a-z0-9._-]/g, '-');
    return 'custom';
  }
  return arch.architecture;
}

export function resolveSymbolicShape(shape: (string | number)[], arch: ModelArchitecture): number[] {
  const headDim = getEffectiveHeadDim(arch);
  const qDim = getQDim(arch);
  const kvDim = getKVDim(arch);

  const lookup: Record<string, number> = {
    hiddenSize: arch.hiddenSize,
    intermediateSize: arch.intermediateSize,
    vocabSize: arch.vocabSize,
    numHeads: arch.numHeads,
    numKVHeads: arch.numKVHeads || arch.numHeads,
    headDim,
    qDim,
    kvDim,
    maxPositionEmbeddings: arch.maxPositionEmbeddings,
    numLayers: arch.numLayers,
    numExperts: arch.numExperts || 4,
    kvLoraRank: arch.kvLoraRank || 64,
    qLoraRank: arch.qLoraRank || 96,
    ssmStateSize: arch.ssmStateSize || 16,
    convKernelSize: arch.convKernelSize || 4,
  };

  if (arch.blueprint?.customDimensions) {
    for (const dim of arch.blueprint.customDimensions) {
      if (dim.key.trim()) {
        lookup[dim.key.trim()] = Math.max(1, Math.floor(dim.value));
      }
    }
  }

  return shape.map((dim) => {
    if (typeof dim === 'number') return Math.max(1, Math.floor(dim));
    const trimmed = dim.trim();
    if (trimmed in lookup) return Math.max(1, lookup[trimmed]);
    const multMatch = trimmed.match(/^([a-zA-Z0-9_]+)\s*\*\s*(\d+)$/);
    if (multMatch && multMatch[1] in lookup) {
      return Math.max(1, lookup[multMatch[1]] * parseInt(multMatch[2], 10));
    }
    const divMatch = trimmed.match(/^([a-zA-Z0-9_]+)\s*\/\s*(\d+)$/);
    if (divMatch && divMatch[1] in lookup) {
      return Math.max(1, Math.floor(lookup[divMatch[1]] / Math.max(1, parseInt(divMatch[2], 10))));
    }
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : 1;
  });
}

function chooseEffectiveDtype(
  requested: QuantizationType,
  shape: number[],
  quantizable: boolean
): QuantizationType {
  if (!quantizable || shape.length < 2) return 'F32';
  const innermost = shape[shape.length - 1];
  if (requested === 'Q4_K_M' && innermost % 256 !== 0) {
    return innermost % 32 === 0 ? 'Q8_0' : 'F16';
  }
  if ((requested === 'Q8_0' || requested === 'Q4_0') && innermost % 32 !== 0) {
    return 'F16';
  }
  return requested;
}

/**
 * Produces the complete tensor plan (descriptors without allocating weight arrays).
 */
export function buildTensorDescriptors(arch: ModelArchitecture): TensorDescriptor[] {
  const descriptors: TensorDescriptor[] = [];
  const requestedQuant = arch.exportConfig.quantization;
  const headDim = getEffectiveHeadDim(arch);
  const qDim = getQDim(arch);
  const kvDim = getKVDim(arch);

  const pushDesc = (
    name: string,
    shape: number[],
    layerType: TensorDescriptor['layerType'],
    quantizable: boolean,
    activation?: TensorDescriptor['activation'],
    connection?: TensorDescriptor['connection']
  ) => {
    const elementCount = shape.reduce((a, b) => a * b, 1);
    const dtype = chooseEffectiveDtype(requestedQuant, shape, quantizable);
    const estimatedBytes = estimateQuantizedBytes(elementCount, dtype);
    descriptors.push({
      name,
      shape,
      dtype,
      layerType,
      activation,
      connection,
      elementCount,
      estimatedBytes,
      quantizable,
    });
  };

  const appendFrontierAugments = () => {
    // Recursive Depth Sharing gates
    const loops = Math.max(1, arch.depthLoops || 1);
    if (loops > 1) {
      for (let l = 0; l < loops; l++) {
        pushDesc(`model.depth_loop_gate.${l}.weight`, [arch.hiddenSize], 'norm', false, 'sigmoid', 'recurrent');
      }
    }

    // Multi-Token Prediction (MTP) Speculative Heads
    const mtpHeads = Math.max(0, Math.min(4, arch.mtpHeads || 0));
    for (let k = 0; k < mtpHeads; k++) {
      pushDesc(`mtp.${k}.enorm.weight`, [arch.hiddenSize], 'mtp', false, 'none', 'skip');
      pushDesc(`mtp.${k}.hnorm.weight`, [arch.hiddenSize], 'mtp', false, 'none', 'skip');
      pushDesc(`mtp.${k}.eh_proj.weight`, [arch.hiddenSize, arch.hiddenSize * 2], 'mtp', true, 'silu', 'skip');
      pushDesc(`mtp.${k}.final_norm.weight`, [arch.hiddenSize], 'mtp', false, 'none', 'skip');
    }
  };

  // Custom / Brand-New Experimental Blueprint
  if (arch.architecture === 'custom' && arch.blueprint) {
    const numExperts = Math.max(1, arch.numExperts || 4);
    for (const layer of arch.blueprint.layers) {
      const repeatMode =
        layer.repeat ??
        (layer.name.includes('{e}')
          ? 'per-expert'
          : layer.name.includes('{i}')
            ? 'per-layer'
            : 'once');
      const shape = resolveSymbolicShape(layer.shape, arch);
      const quantizable = layer.quantizable ?? (layer.type !== 'norm' && shape.length >= 2);

      if (repeatMode === 'per-expert') {
        for (let i = 0; i < arch.numLayers; i++) {
          for (let e = 0; e < numExperts; e++) {
            const name = layer.name.replaceAll('{i}', String(i)).replaceAll('{e}', String(e));
            pushDesc(name, shape, layer.type, quantizable, layer.activation, layer.connection);
          }
        }
      } else if (repeatMode === 'per-layer') {
        for (let i = 0; i < arch.numLayers; i++) {
          const name = layer.name.includes('{i}')
            ? layer.name.replaceAll('{i}', String(i))
            : `layers.${i}.${layer.name}`;
          pushDesc(name, shape, layer.type, quantizable, layer.activation, layer.connection);
        }
      } else {
        pushDesc(layer.name, shape, layer.type, quantizable, layer.activation, layer.connection);
      }
    }
    return descriptors;
  }

  // Hybrid Gated DeltaNet + QK-Norm GQA + Optional Sparse MoE (Qwen 3.5+ / M5 Hydra Paradigm)
  if (arch.architecture === 'hybrid-deltanet') {
    const ratio = Math.max(1, arch.hybridRatio ?? 3); // 3 DeltaNet layers per 1 full GQA layer
    const convK = Math.max(2, arch.convKernelSize || 4);
    const numExperts = arch.numExperts && arch.numExperts > 1 ? arch.numExperts : 0;
    const sharedExperts = arch.numSharedExperts || 0;

    pushDesc('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `model.layers.${i}`;
      const isFullAttention = (i + 1) % (ratio + 1) === 0;
      pushDesc(`${p}.input_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');

      if (isFullAttention) {
        pushDesc(`${p}.self_attn.q_proj.weight`, [qDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
        pushDesc(`${p}.self_attn.q_norm.weight`, [headDim], 'norm', false, 'none', 'sequential');
        pushDesc(`${p}.self_attn.k_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
        pushDesc(`${p}.self_attn.k_norm.weight`, [headDim], 'norm', false, 'none', 'sequential');
        pushDesc(`${p}.self_attn.v_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
        pushDesc(`${p}.self_attn.o_proj.weight`, [arch.hiddenSize, qDim], 'attention', true, 'none', 'residual');
      } else {
        pushDesc(`${p}.linear_attn.in_proj_qkv.weight`, [arch.hiddenSize * 3, arch.hiddenSize], 'deltanet', true, 'silu', 'recurrent');
        pushDesc(`${p}.linear_attn.in_proj_g.weight`, [arch.hiddenSize, arch.hiddenSize], 'deltanet', true, 'sigmoid', 'parallel');
        pushDesc(`${p}.linear_attn.conv1d.weight`, [arch.hiddenSize * 3, convK], 'conv1d', false, 'silu', 'sequential');
        pushDesc(`${p}.linear_attn.beta_proj.weight`, [arch.numHeads, arch.hiddenSize], 'deltanet', false, 'sigmoid', 'recurrent');
        pushDesc(`${p}.linear_attn.a_log`, [arch.numHeads], 'deltanet', false, 'none', 'recurrent');
        pushDesc(`${p}.linear_attn.o_norm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
        pushDesc(`${p}.linear_attn.out_proj.weight`, [arch.hiddenSize, arch.hiddenSize], 'deltanet', true, 'none', 'residual');
      }

      pushDesc(`${p}.post_attention_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');

      if (numExperts > 1) {
        pushDesc(`${p}.mlp.gate.weight`, [numExperts, arch.hiddenSize], 'router', false, 'none', 'parallel');
        for (let e = 0; e < numExperts; e++) {
          pushDesc(`${p}.mlp.experts.${e}.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, arch.activation || 'swiglu', 'parallel');
          pushDesc(`${p}.mlp.experts.${e}.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, 'silu', 'parallel');
          pushDesc(`${p}.mlp.experts.${e}.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'moe', true, 'none', 'residual');
        }
        if (sharedExperts > 0) {
          pushDesc(`${p}.mlp.shared_expert.gate_proj.weight`, [arch.intermediateSize * sharedExperts, arch.hiddenSize], 'mlp', true, 'swiglu', 'parallel');
          pushDesc(`${p}.mlp.shared_expert.up_proj.weight`, [arch.intermediateSize * sharedExperts, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
          pushDesc(`${p}.mlp.shared_expert.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize * sharedExperts], 'mlp', true, 'none', 'residual');
        }
      } else {
        pushDesc(`${p}.mlp.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, arch.activation || 'swiglu', 'parallel');
        pushDesc(`${p}.mlp.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
        pushDesc(`${p}.mlp.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'mlp', true, 'none', 'residual');
      }
    }

    pushDesc('model.norm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // Qwen 2 / Qwen 2.5
  if (arch.architecture === 'qwen2') {
    const useQkvBias = arch.attentionBias ?? true;
    const useMlpBias = arch.mlpBias ?? false;
    pushDesc('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `model.layers.${i}`;
      pushDesc(`${p}.input_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.q_proj.weight`, [qDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      if (useQkvBias) pushDesc(`${p}.self_attn.q_proj.bias`, [qDim], 'attention', false, 'none', 'gqa');
      pushDesc(`${p}.self_attn.k_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      if (useQkvBias) pushDesc(`${p}.self_attn.k_proj.bias`, [kvDim], 'attention', false, 'none', 'gqa');
      pushDesc(`${p}.self_attn.v_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      if (useQkvBias) pushDesc(`${p}.self_attn.v_proj.bias`, [kvDim], 'attention', false, 'none', 'gqa');
      pushDesc(`${p}.self_attn.o_proj.weight`, [arch.hiddenSize, qDim], 'attention', true, 'none', 'residual');
      pushDesc(`${p}.post_attention_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.mlp.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, arch.activation || 'swiglu', 'parallel');
      if (useMlpBias) pushDesc(`${p}.mlp.gate_proj.bias`, [arch.intermediateSize], 'mlp', false, 'none', 'parallel');
      pushDesc(`${p}.mlp.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
      if (useMlpBias) pushDesc(`${p}.mlp.up_proj.bias`, [arch.intermediateSize], 'mlp', false, 'none', 'parallel');
      pushDesc(`${p}.mlp.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'mlp', true, 'none', 'residual');
      if (useMlpBias) pushDesc(`${p}.mlp.down_proj.bias`, [arch.hiddenSize], 'mlp', false, 'none', 'residual');
    }

    pushDesc('model.norm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // Qwen 3 (QK-Norm + independent head_dim + optional Qwen3-MoE)
  if (arch.architecture === 'qwen3') {
    const useQKNorm = arch.useQKNorm ?? true;
    const numExperts = arch.numExperts && arch.numExperts > 1 ? arch.numExperts : 0;
    const sharedExperts = arch.numSharedExperts || 0;
    pushDesc('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `model.layers.${i}`;
      pushDesc(`${p}.input_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.q_proj.weight`, [qDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      if (useQKNorm) pushDesc(`${p}.self_attn.q_norm.weight`, [headDim], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.k_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      if (useQKNorm) pushDesc(`${p}.self_attn.k_norm.weight`, [headDim], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.v_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.o_proj.weight`, [arch.hiddenSize, qDim], 'attention', true, 'none', 'residual');
      pushDesc(`${p}.post_attention_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');

      if (numExperts > 1) {
        pushDesc(`${p}.mlp.gate.weight`, [numExperts, arch.hiddenSize], 'router', false, 'none', 'parallel');
        for (let e = 0; e < numExperts; e++) {
          pushDesc(`${p}.mlp.experts.${e}.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, arch.activation || 'swiglu', 'parallel');
          pushDesc(`${p}.mlp.experts.${e}.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, 'silu', 'parallel');
          pushDesc(`${p}.mlp.experts.${e}.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'moe', true, 'none', 'residual');
        }
        if (sharedExperts > 0) {
          pushDesc(`${p}.mlp.shared_expert.gate_proj.weight`, [arch.intermediateSize * sharedExperts, arch.hiddenSize], 'mlp', true, 'swiglu', 'parallel');
          pushDesc(`${p}.mlp.shared_expert.up_proj.weight`, [arch.intermediateSize * sharedExperts, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
          pushDesc(`${p}.mlp.shared_expert.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize * sharedExperts], 'mlp', true, 'none', 'residual');
        }
      } else {
        pushDesc(`${p}.mlp.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, arch.activation || 'swiglu', 'parallel');
        pushDesc(`${p}.mlp.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
        pushDesc(`${p}.mlp.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'mlp', true, 'none', 'residual');
      }
    }

    pushDesc('model.norm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // DeepSeek Multi-Head Latent Attention (MLA) + MoE
  if (arch.architecture === 'deepseek-mla') {
    const kvRank = Math.max(16, arch.kvLoraRank || 64);
    const qRank = Math.max(16, arch.qLoraRank || 96);
    const numExperts = Math.max(2, arch.numExperts || 6);
    const sharedExperts = Math.max(0, arch.numSharedExperts ?? 1);

    pushDesc('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `model.layers.${i}`;
      pushDesc(`${p}.input_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.q_a_proj.weight`, [qRank, arch.hiddenSize], 'attention', true, 'none', 'sequential');
      pushDesc(`${p}.self_attn.q_a_layernorm.weight`, [qRank], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.q_b_proj.weight`, [qDim, qRank], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.kv_a_proj_with_mqa.weight`, [kvRank + Math.floor(headDim / 2), arch.hiddenSize], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.kv_a_layernorm.weight`, [kvRank], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.kv_b_proj.weight`, [qDim * 2, kvRank], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.o_proj.weight`, [arch.hiddenSize, qDim], 'attention', true, 'none', 'residual');
      pushDesc(`${p}.post_attention_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');

      pushDesc(`${p}.mlp.gate.weight`, [numExperts, arch.hiddenSize], 'router', false, 'none', 'parallel');
      for (let e = 0; e < numExperts; e++) {
        pushDesc(`${p}.mlp.experts.${e}.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, arch.activation || 'swiglu', 'parallel');
        pushDesc(`${p}.mlp.experts.${e}.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, 'silu', 'parallel');
        pushDesc(`${p}.mlp.experts.${e}.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'moe', true, 'none', 'residual');
      }
      if (sharedExperts > 0) {
        pushDesc(`${p}.mlp.shared_experts.gate_proj.weight`, [arch.intermediateSize * sharedExperts, arch.hiddenSize], 'mlp', true, 'swiglu', 'parallel');
        pushDesc(`${p}.mlp.shared_experts.up_proj.weight`, [arch.intermediateSize * sharedExperts, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
        pushDesc(`${p}.mlp.shared_experts.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize * sharedExperts], 'mlp', true, 'none', 'residual');
      }
    }

    pushDesc('model.norm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // Mamba SSM
  if (arch.architecture === 'mamba') {
    const dInner = Math.max(arch.hiddenSize, arch.intermediateSize);
    const dState = Math.max(4, arch.ssmStateSize || 16);
    const dConv = Math.max(2, arch.convKernelSize || 4);
    const dtRank = Math.max(8, Math.ceil(arch.hiddenSize / 16));

    pushDesc('backbone.embeddings.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `backbone.layers.${i}`;
      pushDesc(`${p}.norm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.mixer.in_proj.weight`, [dInner * 2, arch.hiddenSize], 'ssm', true, 'silu', 'parallel');
      pushDesc(`${p}.mixer.conv1d.weight`, [dInner, dConv], 'conv1d', false, 'silu', 'sequential');
      pushDesc(`${p}.mixer.conv1d.bias`, [dInner], 'conv1d', false, 'none', 'sequential');
      pushDesc(`${p}.mixer.x_proj.weight`, [dtRank + dState * 2, dInner], 'ssm', true, 'none', 'recurrent');
      pushDesc(`${p}.mixer.dt_proj.weight`, [dInner, dtRank], 'ssm', true, 'none', 'recurrent');
      pushDesc(`${p}.mixer.dt_proj.bias`, [dInner], 'ssm', false, 'none', 'recurrent');
      pushDesc(`${p}.mixer.A_log`, [dInner, dState], 'ssm', false, 'none', 'recurrent');
      pushDesc(`${p}.mixer.D`, [dInner], 'ssm', false, 'none', 'skip');
      pushDesc(`${p}.mixer.out_proj.weight`, [arch.hiddenSize, dInner], 'linear', true, 'none', 'residual');
    }

    pushDesc('backbone.norm_f.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // GPT-2
  if (arch.architecture === 'gpt2') {
    pushDesc('transformer.wte.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');
    pushDesc('transformer.wpe.weight', [arch.maxPositionEmbeddings, arch.hiddenSize], 'embedding', false, 'none', 'residual');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `transformer.h.${i}`;
      pushDesc(`${p}.ln_1.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.ln_1.bias`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.attn.c_attn.weight`, [arch.hiddenSize * 3, arch.hiddenSize], 'attention', true, 'none', 'sequential');
      pushDesc(`${p}.attn.c_attn.bias`, [arch.hiddenSize * 3], 'attention', false, 'none', 'sequential');
      pushDesc(`${p}.attn.c_proj.weight`, [arch.hiddenSize, arch.hiddenSize], 'attention', true, 'none', 'residual');
      pushDesc(`${p}.attn.c_proj.bias`, [arch.hiddenSize], 'attention', false, 'none', 'residual');
      pushDesc(`${p}.ln_2.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.ln_2.bias`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.mlp.c_fc.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, arch.activation || 'gelu', 'sequential');
      pushDesc(`${p}.mlp.c_fc.bias`, [arch.intermediateSize], 'mlp', false, arch.activation || 'gelu', 'sequential');
      pushDesc(`${p}.mlp.c_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'mlp', true, 'none', 'residual');
      pushDesc(`${p}.mlp.c_proj.bias`, [arch.hiddenSize], 'mlp', false, 'none', 'residual');
    }

    pushDesc('transformer.ln_f.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    pushDesc('transformer.ln_f.bias', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // BERT
  if (arch.architecture === 'bert') {
    pushDesc('embeddings.word_embeddings.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');
    pushDesc('embeddings.position_embeddings.weight', [arch.maxPositionEmbeddings, arch.hiddenSize], 'embedding', false, 'none', 'residual');
    pushDesc('embeddings.token_type_embeddings.weight', [2, arch.hiddenSize], 'embedding', false, 'none', 'residual');
    pushDesc('embeddings.LayerNorm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    pushDesc('embeddings.LayerNorm.bias', [arch.hiddenSize], 'norm', false, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `encoder.layer.${i}`;
      pushDesc(`${p}.attention.self.query.weight`, [arch.hiddenSize, arch.hiddenSize], 'attention', true, 'none', 'sequential');
      pushDesc(`${p}.attention.self.key.weight`, [arch.hiddenSize, arch.hiddenSize], 'attention', true, 'none', 'sequential');
      pushDesc(`${p}.attention.self.value.weight`, [arch.hiddenSize, arch.hiddenSize], 'attention', true, 'none', 'sequential');
      pushDesc(`${p}.attention.output.dense.weight`, [arch.hiddenSize, arch.hiddenSize], 'attention', true, 'none', 'residual');
      pushDesc(`${p}.attention.output.LayerNorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.intermediate.dense.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, arch.activation || 'gelu', 'sequential');
      pushDesc(`${p}.output.dense.weight`, [arch.hiddenSize, arch.intermediateSize], 'mlp', true, 'none', 'residual');
      pushDesc(`${p}.output.LayerNorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    }

    pushDesc('pooler.dense.weight', [arch.hiddenSize, arch.hiddenSize], 'linear', true, 'tanh', 'sequential');
    return descriptors;
  }

  // Mixtral-style Sparse MoE
  if (arch.architecture === 'moe') {
    const numExperts = Math.max(2, arch.numExperts || 4);
    pushDesc('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');

    for (let i = 0; i < arch.numLayers; i++) {
      const p = `model.layers.${i}`;
      pushDesc(`${p}.input_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.self_attn.q_proj.weight`, [qDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.k_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.v_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
      pushDesc(`${p}.self_attn.o_proj.weight`, [arch.hiddenSize, qDim], 'attention', true, 'none', 'residual');
      pushDesc(`${p}.post_attention_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
      pushDesc(`${p}.block_sparse_moe.gate.weight`, [numExperts, arch.hiddenSize], 'router', false, 'none', 'parallel');
      for (let e = 0; e < numExperts; e++) {
        pushDesc(`${p}.block_sparse_moe.experts.${e}.w1.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, arch.activation || 'swiglu', 'parallel');
        pushDesc(`${p}.block_sparse_moe.experts.${e}.w3.weight`, [arch.intermediateSize, arch.hiddenSize], 'moe', true, 'silu', 'parallel');
        pushDesc(`${p}.block_sparse_moe.experts.${e}.w2.weight`, [arch.hiddenSize, arch.intermediateSize], 'moe', true, 'none', 'residual');
      }
    }

    pushDesc('model.norm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    if (!arch.tieWordEmbeddings) {
      pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
    }
    appendFrontierAugments();
    return descriptors;
  }

  // Default: Llama
  const useQKNorm = arch.useQKNorm ?? false;
  const useAttnBias = arch.attentionBias ?? false;
  pushDesc('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], 'embedding', true, 'none', 'sequential');
  for (let i = 0; i < arch.numLayers; i++) {
    const p = `model.layers.${i}`;
    pushDesc(`${p}.input_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    pushDesc(`${p}.self_attn.q_proj.weight`, [qDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
    if (useAttnBias) pushDesc(`${p}.self_attn.q_proj.bias`, [qDim], 'attention', false, 'none', 'gqa');
    if (useQKNorm) pushDesc(`${p}.self_attn.q_norm.weight`, [headDim], 'norm', false, 'none', 'sequential');
    pushDesc(`${p}.self_attn.k_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
    if (useAttnBias) pushDesc(`${p}.self_attn.k_proj.bias`, [kvDim], 'attention', false, 'none', 'gqa');
    if (useQKNorm) pushDesc(`${p}.self_attn.k_norm.weight`, [headDim], 'norm', false, 'none', 'sequential');
    pushDesc(`${p}.self_attn.v_proj.weight`, [kvDim, arch.hiddenSize], 'attention', true, 'none', 'gqa');
    if (useAttnBias) pushDesc(`${p}.self_attn.v_proj.bias`, [kvDim], 'attention', false, 'none', 'gqa');
    pushDesc(`${p}.self_attn.o_proj.weight`, [arch.hiddenSize, qDim], 'attention', true, 'none', 'residual');
    pushDesc(`${p}.post_attention_layernorm.weight`, [arch.hiddenSize], 'norm', false, 'none', 'sequential');
    pushDesc(`${p}.mlp.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, arch.activation || 'swiglu', 'parallel');
    pushDesc(`${p}.mlp.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], 'mlp', true, 'silu', 'parallel');
    pushDesc(`${p}.mlp.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], 'mlp', true, 'none', 'residual');
  }
  pushDesc('model.norm.weight', [arch.hiddenSize], 'norm', false, 'none', 'sequential');
  if (!arch.tieWordEmbeddings) {
    pushDesc('lm_head.weight', [arch.vocabSize, arch.hiddenSize], 'linear', true, 'none', 'sequential');
  }
  appendFrontierAugments();

  return descriptors;
}

export function convertArchitectureToBlueprint(arch: ModelArchitecture): ModelBlueprint {
  const probeArch: ModelArchitecture = {
    ...arch,
    numLayers: 1,
    numExperts: arch.numExperts && arch.numExperts > 1 ? 1 : arch.numExperts,
  };
  const sampleDescriptors = buildTensorDescriptors(probeArch);
  const headDim = getEffectiveHeadDim(arch);
  const qDim = getQDim(arch);
  const kvDim = getKVDim(arch);

  const symbolizeDim = (n: number): string | number => {
    if (n === arch.vocabSize) return 'vocabSize';
    if (n === arch.hiddenSize) return 'hiddenSize';
    if (n === arch.hiddenSize * 3) return 'hiddenSize*3';
    if (n === arch.hiddenSize * 2) return 'hiddenSize*2';
    if (n === arch.intermediateSize) return 'intermediateSize';
    if (n === qDim) return 'qDim';
    if (n === kvDim) return 'kvDim';
    if (n === headDim) return 'headDim';
    if (n === arch.maxPositionEmbeddings) return 'maxPositionEmbeddings';
    return n;
  };

  const layers: LayerDefinition[] = sampleDescriptors.map((d, idx) => {
    let templatedName = d.name
      .replace(/\.layers\.0\./g, '.layers.{i}.')
      .replace(/\.h\.0\./g, '.h.{i}.')
      .replace(/\.layer\.0\./g, '.layer.{i}.')
      .replace(/\.blocks\.0\./g, '.blocks.{i}.');

    const isExpert = /\.experts\.0\./.test(templatedName);
    if (isExpert) {
      templatedName = templatedName.replace(/\.experts\.0\./g, '.experts.{e}.');
    }

    const repeat: LayerDefinition['repeat'] = isExpert
      ? 'per-expert'
      : templatedName.includes('{i}')
        ? 'per-layer'
        : 'once';

    return {
      id: `fork_${idx}`,
      name: templatedName,
      type: d.layerType,
      shape: d.shape.map(symbolizeDim),
      repeat,
      activation: d.activation || 'none',
      connection: d.connection || 'sequential',
      quantizable: d.quantizable,
    };
  });

  return {
    customFamilyName: `${arch.architecture}-custom`,
    description: `Forked from ${arch.name} (${arch.architecture})`,
    customDimensions: [],
    customMetadata: [{ key: 'experimental.forked_from', value: arch.architecture, type: 'string' }],
    layers,
  };
}

export function auditArchitecture(arch: ModelArchitecture): ArchitectureAudit {
  const descriptors = buildTensorDescriptors(arch);
  const issues: ValidationIssue[] = [];

  let paramCount = 0;
  let moeRoutedParams = 0;
  let estimatedFileBytes = 0;
  const breakdown = { embeddings: 0, attention: 0, mlp: 0, norms: 0, other: 0 };
  const seenNames = new Set<string>();

  for (const d of descriptors) {
    paramCount += d.elementCount;
    estimatedFileBytes += d.estimatedBytes;

    if (d.layerType === 'moe') {
      moeRoutedParams += d.elementCount;
    }

    if (seenNames.has(d.name)) {
      issues.push({
        severity: 'error',
        code: 'DUPLICATE_TENSOR',
        message: `Duplicate tensor name "${d.name}". Use "{i}" or "{e}" tokens or set repeat to "once".`,
      });
    }
    seenNames.add(d.name);

    if (d.layerType === 'embedding') breakdown.embeddings += d.elementCount;
    else if (
      d.layerType === 'attention' ||
      d.layerType === 'deltanet' ||
      d.layerType === 'ssm' ||
      d.layerType === 'conv1d'
    ) {
      breakdown.attention += d.elementCount;
    } else if (d.layerType === 'mlp' || d.layerType === 'moe' || d.layerType === 'router') {
      breakdown.mlp += d.elementCount;
    } else if (d.layerType === 'norm') {
      breakdown.norms += d.elementCount;
    } else {
      breakdown.other += d.elementCount;
    }
  }

  const numExperts = Math.max(1, arch.numExperts || 1);
  const activeExperts = Math.min(numExperts, Math.max(1, arch.expertsPerToken || 2));
  const activeParamCount =
    moeRoutedParams > 0 && numExperts > 1
      ? Math.round(paramCount - moeRoutedParams + (moeRoutedParams * activeExperts) / numExperts)
      : paramCount;

  const effectiveVirtualLayers = arch.numLayers * Math.max(1, arch.depthLoops || 1);

  if (!arch.name.trim()) {
    issues.push({
      severity: 'error',
      code: 'EMPTY_NAME',
      message: 'Model name cannot be empty.',
    });
  }

  if (!arch.headDim && arch.architecture !== 'mamba' && arch.hiddenSize % arch.numHeads !== 0) {
    issues.push({
      severity: 'error',
      code: 'HEAD_DIVISIBILITY',
      message: `Hidden size (${arch.hiddenSize}) must be divisible by attention heads (${arch.numHeads}), or set an explicit Head Dim.`,
    });
  }

  const kvHeads = arch.numKVHeads || arch.numHeads;
  if (arch.architecture !== 'mamba' && (kvHeads > arch.numHeads || arch.numHeads % kvHeads !== 0)) {
    issues.push({
      severity: 'error',
      code: 'GQA_DIVISIBILITY',
      message: `Query heads (${arch.numHeads}) must be a multiple of KV heads (${kvHeads}).`,
    });
  }

  const alignment = arch.exportConfig.alignment;
  if (alignment < 1 || (alignment & (alignment - 1)) !== 0) {
    issues.push({
      severity: 'warning',
      code: 'ALIGNMENT_NON_POW2',
      message: `Alignment (${alignment}B) is not a power of two; llama.cpp requires 32B or 64B for mmap.`,
    });
  }

  if (arch.exportConfig.quantization === 'Q4_K_M' && arch.hiddenSize % 256 !== 0) {
    issues.push({
      severity: 'info',
      code: 'Q4K_FALLBACK',
      message: `Hidden size ${arch.hiddenSize} is not divisible by 256; unaligned matrices fall back to Q8_0/F16.`,
    });
  }

  if (arch.architecture === 'custom' && (!arch.blueprint || arch.blueprint.layers.length === 0)) {
    issues.push({
      severity: 'error',
      code: 'EMPTY_BLUEPRINT',
      message: 'Custom architecture blueprint requires at least one layer definition.',
    });
  }

  if (estimatedFileBytes > 512 * 1024 * 1024) {
    issues.push({
      severity: 'info',
      code: 'LARGE_MODEL_PIPELINE',
      message: `Target binary is ${(estimatedFileBytes / 1024 / 1024 / 1024).toFixed(2)} GB — use the Grow & Train studio to export the M5 MLX/PyTorch growth bundle or forge a compact seed in-browser.`,
    });
  }

  const hasError = issues.some((i) => i.severity === 'error');
  return {
    valid: !hasError,
    paramCount,
    activeParamCount,
    effectiveVirtualLayers,
    tensorCount: descriptors.length,
    estimatedFileBytes,
    breakdown,
    issues,
  };
}

function initializeWeights(
  desc: TensorDescriptor,
  arch: ModelArchitecture,
  rng: () => number
): Float32Array {
  const n = desc.elementCount;
  const out = new Float32Array(n);

  if (desc.layerType === 'norm' || desc.name.endsWith('.bias') || desc.name.endsWith('.D')) {
    const fillVal = desc.name.endsWith('.bias') ? 0.0 : 1.0;
    out.fill(fillVal);
    return out;
  }

  if (desc.name.endsWith('.A_log') || desc.name.endsWith('.a_log')) {
    const dState = desc.shape[desc.shape.length - 1] || 16;
    for (let i = 0; i < n; i++) {
      out[i] = Math.log((i % dState) + 1);
    }
    return out;
  }

  const fanIn = desc.shape[desc.shape.length - 1] || 1;
  const fanOut = desc.shape[0] || fanIn;
  const method = arch.initMethod || 'xavier';

  if (method === 'uniform') {
    const limit = Math.sqrt(6 / (fanIn + fanOut));
    for (let i = 0; i < n; i++) {
      out[i] = (rng() * 2 - 1) * limit;
    }
    return out;
  }

  let std = 0.02;
  if (method === 'xavier') {
    std = Math.sqrt(2 / (fanIn + fanOut));
  } else if (method === 'kaiming') {
    std = Math.sqrt(2 / fanIn);
  }

  for (let i = 0; i < n; i++) {
    out[i] = nextGaussian(rng) * std;
  }
  return out;
}

export async function generateModelTensors(
  arch: ModelArchitecture,
  onProgress?: (completed: number, total: number, currentTensor: string) => void
): Promise<TensorInfo[]> {
  const descriptors = buildTensorDescriptors(arch);
  const rng = createSeededRng(arch.seed ?? 42);
  const tensors: TensorInfo[] = [];

  for (let idx = 0; idx < descriptors.length; idx++) {
    const desc = descriptors[idx];
    const f32 = initializeWeights(desc, arch, rng);
    const stats = computeTensorStats(f32);
    const encoded = encodeTensorData(f32, desc.dtype);

    tensors.push({
      name: desc.name,
      shape: desc.shape,
      dtype: desc.dtype,
      layerType: desc.layerType,
      activation: desc.activation,
      connection: desc.connection,
      elementCount: desc.elementCount,
      byteLength: encoded.byteLength,
      data: encoded,
      stats,
    });

    if (onProgress && (idx % 4 === 0 || idx === descriptors.length - 1)) {
      onProgress(idx + 1, descriptors.length, desc.name);
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return tensors;
}

export function calculateParameterCount(arch: ModelArchitecture): number {
  return buildTensorDescriptors(arch).reduce((sum, d) => sum + d.elementCount, 0);
}

export function generateLlamaTensors(arch: ModelArchitecture): TensorInfo[] {
  const descriptors = buildTensorDescriptors(arch);
  const rng = createSeededRng(arch.seed ?? 42);
  return descriptors.map((desc) => {
    const f32 = initializeWeights(desc, arch, rng);
    const encoded = encodeTensorData(f32, desc.dtype);
    return {
      name: desc.name,
      shape: desc.shape,
      dtype: desc.dtype,
      layerType: desc.layerType,
      activation: desc.activation,
      connection: desc.connection,
      elementCount: desc.elementCount,
      byteLength: encoded.byteLength,
      data: encoded,
      stats: computeTensorStats(f32),
    };
  });
}

export const generateCustomTensors = generateLlamaTensors;
