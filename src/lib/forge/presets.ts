import { ModelArchitecture } from './types';

export const PRESETS: Record<string, ModelArchitecture> = {
  'micro-llama': {
    name: 'micro-llama',
    hiddenSize: 256,
    numLayers: 4,
    numHeads: 8,
    intermediateSize: 1024,
    vocabSize: 32000,
    maxPositionEmbeddings: 2048,
    architecture: 'llama',
    vocabSource: 'llama-default',
    exportConfig: { quantization: 'F32', alignment: 32 }
  },
  'small-llama': {
    name: 'small-llama',
    hiddenSize: 512,
    numLayers: 8,
    numHeads: 16,
    intermediateSize: 2048,
    vocabSize: 32000,
    maxPositionEmbeddings: 2048,
    architecture: 'llama',
    vocabSource: 'llama-default',
    exportConfig: { quantization: 'F32', alignment: 32 }
  },
  'medium-llama': {
    name: 'medium-llama',
    hiddenSize: 1024,
    numLayers: 12,
    numHeads: 32,
    intermediateSize: 4096,
    vocabSize: 32000,
    maxPositionEmbeddings: 4096,
    architecture: 'llama',
    vocabSource: 'llama-default',
    exportConfig: { quantization: 'F32', alignment: 32 }
  },
  'tiny-gpt2': {
    name: 'tiny-gpt2',
    hiddenSize: 128,
    numLayers: 2,
    numHeads: 4,
    intermediateSize: 512,
    vocabSize: 50257,
    maxPositionEmbeddings: 1024,
    architecture: 'gpt2',
    vocabSource: 'gpt2-default',
    exportConfig: { quantization: 'F32', alignment: 32 }
  }
};
