import { ModelArchitecture, TensorInfo, LayerDefinition } from './types';

function createRandomTensor(name: string, shape: number[], arch: ModelArchitecture): TensorInfo {
  const size = shape.reduce((a, b) => a * b, 1);
  const quantization = arch.exportConfig.quantization;
  
  // Determine simulated dtype and data container
  let dtype: TensorInfo['dtype'] = quantization;
  let data: Float32Array | Uint8Array;

  if (quantization === 'F32' || quantization === 'F16') {
    data = new Float32Array(size);
    // Xavier/Glorot initialization or simple random
    const std = Math.sqrt(2 / (shape[0] + (shape[1] || shape[0])));
    for (let i = 0; i < size; i++) {
      data[i] = (Math.random() * 2 - 1) * std;
    }
  } else {
    // For Q8 or Q4 simulation, we use Uint8Array
    data = new Uint8Array(size);
    for (let i = 0; i < size; i++) {
      data[i] = Math.floor(Math.random() * 256);
    }
  }
  
  return { name, shape, dtype, data: data as any };
}

function resolveShape(shape: (string | number)[], arch: ModelArchitecture): number[] {
  return shape.map(s => {
    if (typeof s === 'number') return s;
    const lookup: Record<string, number> = {
      'hiddenSize': arch.hiddenSize,
      'intermediateSize': arch.intermediateSize,
      'vocabSize': arch.vocabSize,
      'numHeads': arch.numHeads,
      'maxPositionEmbeddings': arch.maxPositionEmbeddings,
      'numLayers': arch.numLayers
    };
    return lookup[s] || 0;
  });
}

export function generateCustomTensors(arch: ModelArchitecture): TensorInfo[] {
  if (!arch.blueprint) return [];
  const tensors: TensorInfo[] = [];

  for (let i = 0; i < arch.numLayers; i++) {
    for (const layer of arch.blueprint.layers) {
      const name = layer.name.replace('{i}', i.toString());
      const shape = resolveShape(layer.shape, arch);
      tensors.push(createRandomTensor(name, shape, arch));
    }
  }

  return tensors;
}

export function generateLlamaTensors(arch: ModelArchitecture): TensorInfo[] {
  const tensors: TensorInfo[] = [];

  // Embedding
  tensors.push(createRandomTensor('model.embed_tokens.weight', [arch.vocabSize, arch.hiddenSize], arch));

  // Layers
  for (let i = 0; i < arch.numLayers; i++) {
    const prefix = `model.layers.${i}`;
    tensors.push(createRandomTensor(`${prefix}.input_layernorm.weight`, [arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.self_attn.q_proj.weight`, [arch.hiddenSize, arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.self_attn.k_proj.weight`, [arch.hiddenSize, arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.self_attn.v_proj.weight`, [arch.hiddenSize, arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.self_attn.o_proj.weight`, [arch.hiddenSize, arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.post_attention_layernorm.weight`, [arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.mlp.gate_proj.weight`, [arch.intermediateSize, arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.mlp.up_proj.weight`, [arch.intermediateSize, arch.hiddenSize], arch));
    tensors.push(createRandomTensor(`${prefix}.mlp.down_proj.weight`, [arch.hiddenSize, arch.intermediateSize], arch));
  }

  // Final Norm & Head
  tensors.push(createRandomTensor('model.norm.weight', [arch.hiddenSize], arch));
  tensors.push(createRandomTensor('lm_head.weight', [arch.vocabSize, arch.hiddenSize], arch));

  return tensors;
}

export function calculateParameterCount(arch: ModelArchitecture): number {
  if (arch.architecture === 'custom' && arch.blueprint) {
    let count = 0;
    for (let i = 0; i < arch.numLayers; i++) {
      for (const layer of arch.blueprint.layers) {
        const shape = resolveShape(layer.shape, arch);
        count += shape.reduce((a, b) => a * b, 1);
      }
    }
    return count;
  }

  let count = 0;
  // Embedding
  count += arch.vocabSize * arch.hiddenSize;
  // Layers
  const layerParams = (
    arch.hiddenSize + // input_layernorm
    arch.hiddenSize * arch.hiddenSize * 4 + // q, k, v, o
    arch.hiddenSize + // post_attn_layernorm
    arch.intermediateSize * arch.hiddenSize * 2 + // gate, up
    arch.hiddenSize * arch.intermediateSize // down
  );
  count += layerParams * arch.numLayers;
  // Final
  count += arch.hiddenSize; // norm
  count += arch.vocabSize * arch.hiddenSize; // lm_head
  return count;
}
