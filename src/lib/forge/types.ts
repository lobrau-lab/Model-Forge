export type QuantizationType = 'F32' | 'F16' | 'BF16' | 'Q8_0' | 'Q4_0' | 'Q4_K_M' | 'IQ4_NL';

export type ArchitectureFamily =
  | 'hybrid-deltanet'
  | 'qwen2'
  | 'qwen3'
  | 'llama'
  | 'deepseek-mla'
  | 'mamba'
  | 'moe'
  | 'gpt2'
  | 'bert'
  | 'custom';

export type VocabSource =
  | 'qwen-bpe'
  | 'llama-default'
  | 'llama3-tiktoken'
  | 'gpt2-default'
  | 'bert-wordpiece'
  | 'dictionary-com'
  | 'custom';

export type InitMethod = 'xavier' | 'kaiming' | 'normal' | 'uniform';

export type PositionalEncoding = 'rope' | 'yarn' | 'alibi' | 'learned' | 'nope';

export type NormType = 'rmsnorm' | 'layernorm' | 'qk-norm' | 'groupnorm' | 'none';

export type AttentionVariant =
  | 'mha'
  | 'gqa'
  | 'mqa'
  | 'mla'
  | 'deltanet-hybrid'
  | 'sliding-window'
  | 'linear'
  | 'ssm';

export type LayerType =
  | 'embedding'
  | 'linear'
  | 'norm'
  | 'attention'
  | 'deltanet'
  | 'mlp'
  | 'moe'
  | 'ssm'
  | 'conv1d'
  | 'router'
  | 'memory'
  | 'mtp'
  | 'custom';

export type ActivationType =
  | 'swiglu'
  | 'geglu'
  | 'silu'
  | 'gelu'
  | 'relu'
  | 'relu2'
  | 'mish'
  | 'tanh'
  | 'sigmoid'
  | 'none';

export type ConnectionPattern =
  | 'sequential'
  | 'residual'
  | 'parallel'
  | 'gqa'
  | 'recurrent'
  | 'memory-gate'
  | 'skip';

export interface ExportConfig {
  quantization: QuantizationType;
  alignment: number;
  maxShardSize?: number; // GB
  maxShardSizeMB?: number; // MB (takes priority if set)
  includeConfigJson?: boolean;
  includeTokenizerMetadata?: boolean;
}

export interface LayerDefinition {
  id?: string;
  type: LayerType;
  name: string;
  shape: (string | number)[];
  repeat?: 'once' | 'per-layer' | 'per-expert';
  activation?: ActivationType;
  connection?: ConnectionPattern;
  quantizable?: boolean;
}

export interface CustomDimension {
  key: string;
  value: number;
}

export interface CustomMetadataEntry {
  key: string;
  value: string;
  type: 'string' | 'number' | 'boolean';
}

export interface ModelBlueprint {
  description?: string;
  customFamilyName?: string;
  customDimensions?: CustomDimension[];
  customMetadata?: CustomMetadataEntry[];
  layers: LayerDefinition[];
}

export interface ModelArchitecture {
  name: string;
  hiddenSize: number;
  numLayers: number;
  numHeads: number;
  numKVHeads?: number;
  headDim?: number;
  intermediateSize: number;
  vocabSize: number;
  maxPositionEmbeddings: number;
  architecture: ArchitectureFamily;
  vocabSource?: VocabSource;
  // Modern architecture controls
  positionalEncoding?: PositionalEncoding;
  normType?: NormType;
  attentionVariant?: AttentionVariant;
  ropeTheta?: number;
  ropeScalingFactor?: number;
  rmsNormEps?: number;
  attentionBias?: boolean;
  mlpBias?: boolean;
  useQKNorm?: boolean;
  slidingWindow?: number;
  tieWordEmbeddings?: boolean;
  // Frontier M5 / Qwen 3.5+ capabilities
  hybridRatio?: number; // e.g. 3 means 3 linear/DeltaNet layers per 1 full GQA layer
  mtpHeads?: number; // Multi-Token Prediction speculative heads (0..4)
  depthLoops?: number; // Recursive depth sharing multiplier (1 = standard, 2 = 2x virtual depth)
  // MoE & Latent / SSM parameters
  numExperts?: number;
  expertsPerToken?: number;
  numSharedExperts?: number;
  kvLoraRank?: number;
  qLoraRank?: number;
  ssmStateSize?: number;
  convKernelSize?: number;
  activation?: ActivationType;
  initMethod?: InitMethod;
  seed?: number;
  exportConfig: ExportConfig;
  blueprint?: ModelBlueprint;
}

export interface TensorStats {
  min: number;
  max: number;
  mean: number;
  std: number;
  histogram: number[];
}

export interface TensorInfo {
  name: string;
  shape: number[];
  dtype: QuantizationType | 'I32' | 'I16' | 'I8' | 'U8';
  layerType?: LayerType;
  activation?: ActivationType;
  connection?: ConnectionPattern;
  elementCount: number;
  byteLength: number;
  data: Float32Array | Uint16Array | Int32Array | Uint8Array;
  stats?: TensorStats;
}

export interface TensorDescriptor {
  name: string;
  shape: number[];
  dtype: QuantizationType;
  layerType: LayerType;
  activation?: ActivationType;
  connection?: ConnectionPattern;
  elementCount: number;
  estimatedBytes: number;
  quantizable: boolean;
}

export interface ValidationIssue {
  severity: 'error' | 'warning' | 'info';
  code: string;
  message: string;
}

export interface ArchitectureAudit {
  valid: boolean;
  paramCount: number;
  activeParamCount: number;
  effectiveVirtualLayers: number;
  tensorCount: number;
  estimatedFileBytes: number;
  breakdown: {
    embeddings: number;
    attention: number;
    mlp: number;
    norms: number;
    other: number;
  };
  issues: ValidationIssue[];
}

export interface InspectedFileReport {
  filename: string;
  format: 'GGUF' | 'SAFETENSORS' | 'UNKNOWN';
  fileSizeBytes: number;
  version?: number;
  alignment?: number;
  tensorCount: number;
  totalParams: number;
  metadata: Record<string, string | number | boolean>;
  tensors: Array<{
    name: string;
    dtype: string;
    shape: number[];
    offset: number;
    byteLength?: number;
    aligned?: boolean;
  }>;
  sha256?: string;
  valid: boolean;
  issues: string[];
}

// Universal Inference Server & Teacher–Student Growth Types
export type ServerProviderType =
  | 'llama-cpp'
  | 'mlx-lm'
  | 'ollama'
  | 'lm-studio'
  | 'vllm'
  | 'openai-compat';

export interface InferenceServerConfig {
  provider: ServerProviderType;
  baseUrl: string;
  apiKey: string;
  teacherModel: string;
  studentModel?: string;
  temperature: number;
  maxTokens: number;
  requestLogprobs: boolean;
}

export interface DistillationSample {
  id: string;
  stageId: string;
  domain: string;
  prompt: string;
  teacherResponse: string;
  reasoningTrace?: string;
  teacherModel: string;
  tokensGenerated: number;
  latencyMs: number;
  topLogprobsCaptured: boolean;
  source: 'live-server' | 'synthetic-dry-run';
  createdAt: string;
}

export type GrowthOperation =
  | 'seed-init'
  | 'curriculum-distill'
  | 'net2wider'
  | 'net2deeper'
  | 'moe-upcycle'
  | 'mtp-graft'
  | 'grpo-qat-calibrate';

export interface GrowthStageSpec {
  id: string;
  index: number;
  title: string;
  operation: GrowthOperation;
  objective: string;
  lossFormula: string;
  recommendedTokensB: number;
  targetArch: ModelArchitecture;
  estimatedParams: number;
  activeParams: number;
  estimatedM5SizeBytes: number;
  prompts: Array<{ domain: string; prompt: string }>;
}
