export interface ExportConfig {
  quantization: 'F32' | 'F16' | 'Q8_0' | 'Q4_K_M';
  alignment: number;
  maxShardSize?: number;
}

export interface LayerDefinition {
  type: 'linear' | 'norm' | 'embedding' | 'attention' | 'custom';
  name: string;
  shape: (string | number)[]; // e.g. ['vocabSize', 'hiddenSize']
  activation?: 'relu' | 'gelu' | 'silu' | 'swish' | 'none';
}

export interface ModelBlueprint {
  layers: LayerDefinition[];
}

export interface ModelArchitecture {
  name: string;
  hiddenSize: number;
  numLayers: number;
  numHeads: number;
  intermediateSize: number;
  vocabSize: number;
  maxPositionEmbeddings: number;
  architecture: 'llama' | 'gpt2' | 'bert' | 'custom';
  vocabSource?: 'llama-default' | 'gpt2-default' | 'dictionary-com' | 'custom';
  exportConfig: ExportConfig;
  blueprint?: ModelBlueprint;
}

export interface TensorInfo {
  name: string;
  shape: number[];
  dtype: 'F32' | 'F16' | 'BF16' | 'Q8_0' | 'Q4_K_M' | 'I32' | 'I16' | 'I8';
  data: Float32Array | Int32Array | Uint8Array;
}
