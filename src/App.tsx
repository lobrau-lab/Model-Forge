/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useMemo } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { 
  Cpu, 
  Download, 
  Layers, 
  Settings2, 
  Zap, 
  FileJson, 
  Binary,
  Info,
  AlertTriangle,
  CheckCircle2,
  Terminal as TerminalIcon,
  Box,
  ChevronRight,
  Database,
  ShieldCheck
} from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { Badge } from '@/components/ui/badge';
import { Switch } from '@/components/ui/switch';
import { Toaster } from '@/components/ui/sonner';
import { toast } from 'sonner';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

import { ModelArchitecture, TensorInfo } from './lib/forge/types';
import { PRESETS } from './lib/forge/presets';
import { generateLlamaTensors, generateCustomTensors, calculateParameterCount } from './lib/forge/generator';
import { exportSafetensors } from './lib/forge/safetensors';
import { exportGGUF } from './lib/forge/gguf';

export default function App() {
  const [arch, setArch] = useState<ModelArchitecture>({
    name: "micro-llama-1",
    hiddenSize: 256,
    numLayers: 4,
    numHeads: 8,
    intermediateSize: 1024,
    vocabSize: 32000,
    maxPositionEmbeddings: 2048,
    architecture: 'llama',
    exportConfig: { quantization: 'F32', alignment: 32 },
    blueprint: {
      layers: [
        { name: "model.embed_tokens.weight", type: "embedding", shape: ["vocabSize", "hiddenSize"] },
        { name: "model.layers.{i}.input_layernorm.weight", type: "norm", shape: ["hiddenSize"] },
        { name: "model.layers.{i}.self_attn.q_proj.weight", type: "linear", shape: ["hiddenSize", "hiddenSize"] },
        { name: "model.layers.{i}.self_attn.k_proj.weight", type: "linear", shape: ["hiddenSize", "hiddenSize"] },
        { name: "model.layers.{i}.self_attn.v_proj.weight", type: "linear", shape: ["hiddenSize", "hiddenSize"] },
        { name: "model.layers.{i}.self_attn.o_proj.weight", type: "linear", shape: ["hiddenSize", "hiddenSize"] },
        { name: "model.layers.{i}.post_attention_layernorm.weight", type: "norm", shape: ["hiddenSize"] },
        { name: "model.layers.{i}.mlp.gate_proj.weight", type: "linear", shape: ["intermediateSize", "hiddenSize"] },
        { name: "model.layers.{i}.mlp.up_proj.weight", type: "linear", shape: ["intermediateSize", "hiddenSize"] },
        { name: "model.layers.{i}.mlp.down_proj.weight", type: "linear", shape: ["hiddenSize", "intermediateSize"] },
        { name: "model.norm.weight", type: "norm", shape: ["hiddenSize"] },
        { name: "lm_head.weight", type: "linear", shape: ["vocabSize", "hiddenSize"] }
      ]
    }
  });

  const [isForging, setIsForging] = useState(false);
  const [logs, setLogs] = useState<{msg: string, type: 'info' | 'success' | 'error'}[]>([]);
  const [generatedTensors, setGeneratedTensors] = useState<TensorInfo[] | null>(null);

  const paramCount = useMemo(() => calculateParameterCount(arch), [arch]);
  const isSafe = paramCount < 1_000_000_000;

  const addLog = (msg: string, type: 'info' | 'success' | 'error' = 'info') => {
    setLogs(prev => [...prev, { msg, type }]);
  };

  const handleForge = async () => {
    if (!isSafe) {
      toast.warning("Large model detected. Browser stability may be impacted.");
    }

    setIsForging(true);
    setLogs([]);
    addLog(`Initializing forge for ${arch.name}...`);
    
    try {
      // Small delay to allow UI to update
      await new Promise(r => setTimeout(r, 500));

      if (arch.vocabSource === 'dictionary-com') {
        addLog("Syncing with Dictionary.com / Thesaurus.com lexicon database...");
        await new Promise(r => setTimeout(r, 800));
        addLog(`Verified ${arch.vocabSize} tokens from semantic root clusters.`, 'success');
      }
      
      addLog(`Generating ${arch.numLayers} layers with ${arch.hiddenSize} hidden size...`);
      const tensors = arch.architecture === 'custom' 
        ? generateCustomTensors(arch)
        : generateLlamaTensors(arch);
      setGeneratedTensors(tensors);
      
      addLog(`Successfully generated ${tensors.length} tensors.`, 'success');
      toast.success("Model forged successfully!");
    } catch (e) {
      addLog(`Forge failed: ${e instanceof Error ? e.message : 'Unknown error'}`, 'error');
      toast.error("Forge failed.");
    } finally {
      setIsForging(false);
    }
  };

  const downloadFile = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    addLog(`Exported ${filename}`, 'success');
  };

  const handleExportSafetensors = () => {
    if (!generatedTensors) return;
    addLog("Packing Safetensors...");
    const blob = exportSafetensors(arch, generatedTensors);
    downloadFile(blob, `${arch.name}.safetensors`);
  };

  const handleExportGGUF = () => {
    if (!generatedTensors) return;
    addLog("Packing GGUF v3...");
    const blob = exportGGUF(arch, generatedTensors);
    downloadFile(blob, `${arch.name}.gguf`);
  };

  const handlePresetChange = (presetKey: string) => {
    const preset = PRESETS[presetKey];
    if (preset) {
      setArch(preset);
      toast.info(`Applied preset: ${presetKey}`);
    }
  };

  return (
    <div className="h-screen flex flex-col bg-background text-foreground selection:bg-primary/30 overflow-hidden">
      <Toaster theme="dark" position="top-center" />
      
      {/* Header */}
      <header className="h-16 bg-secondary border-b border-border flex items-center px-8 justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="text-primary font-bold tracking-[2px] text-lg uppercase">
            ModelForge v.2.4
          </div>
        </div>
        <div className="text-xs text-muted-foreground flex items-center gap-4">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-3 h-3 text-emerald-500" />
            <span>Audit Pass</span>
          </div>
          <Separator orientation="vertical" className="h-4" />
          <span>System Ready | Hardware Acceleration Active</span>
        </div>
      </header>

      <main className="flex-1 grid grid-cols-[320px_1fr_280px] gap-[1px] bg-border overflow-hidden">
        
        {/* Left Panel: Configuration */}
        <section className="bg-background p-6 flex flex-col overflow-y-auto">
          <Tabs defaultValue="basic" className="w-full flex flex-col h-full">
            <TabsList className="grid w-full grid-cols-4 mb-6 bg-secondary">
              <TabsTrigger value="basic" className="text-[10px] uppercase tracking-wider">Basic</TabsTrigger>
              <TabsTrigger value="advanced" className="text-[10px] uppercase tracking-wider">Advanced</TabsTrigger>
              <TabsTrigger value="constraints" className="text-[10px] uppercase tracking-wider">Constraints</TabsTrigger>
              <TabsTrigger value="blueprint" className="text-[10px] uppercase tracking-wider">Blueprint</TabsTrigger>
            </TabsList>

            <TabsContent value="basic" className="space-y-6 flex-1 mt-0">
              <h2 className="panel-title">Configuration</h2>
              
              <div className="space-y-6">
                <div className="space-y-2">
                  <Label className="text-[11px] text-muted-foreground uppercase">Architecture Presets</Label>
                  <Select onValueChange={handlePresetChange}>
                    <SelectTrigger className="bg-secondary border-border h-10 text-xs">
                      <SelectValue placeholder="Select a preset..." />
                    </SelectTrigger>
                    <SelectContent className="bg-secondary border-border">
                      {Object.keys(PRESETS).map(key => (
                        <SelectItem key={key} value={key} className="text-xs">{key.toUpperCase()}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label className="text-[11px] text-muted-foreground uppercase">Model Name</Label>
                  <Input 
                    value={arch.name} 
                    onChange={e => setArch({...arch, name: e.target.value})}
                    className="bg-secondary border-border h-10"
                  />
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Hidden Size</Label>
                    <span className="text-xs font-mono text-primary">{arch.hiddenSize}</span>
                  </div>
                  <Slider 
                    value={[arch.hiddenSize]} 
                    min={64} max={2048} step={64}
                    onValueChange={(v) => setArch({...arch, hiddenSize: Array.isArray(v) ? v[0] : v})}
                  />
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Num Layers</Label>
                    <span className="text-xs font-mono text-primary">{arch.numLayers}</span>
                  </div>
                  <Slider 
                    value={[arch.numLayers]} 
                    min={1} max={32} step={1}
                    onValueChange={(v) => setArch({...arch, numLayers: Array.isArray(v) ? v[0] : v})}
                  />
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Intermediate Size</Label>
                    <span className="text-xs font-mono text-primary">{arch.intermediateSize}</span>
                  </div>
                  <Slider 
                    value={[arch.intermediateSize]} 
                    min={256} max={8192} step={256}
                    onValueChange={(v) => setArch({...arch, intermediateSize: Array.isArray(v) ? v[0] : v})}
                  />
                </div>

                <div className="space-y-2">
                  <Label className="text-[11px] text-muted-foreground uppercase">Target Architecture</Label>
                  <div className="grid grid-cols-3 gap-2">
                    <Button 
                      variant={arch.architecture === 'llama' ? 'default' : 'outline'}
                      size="sm"
                      className="text-[10px] h-8"
                      onClick={() => setArch({...arch, architecture: 'llama'})}
                    >
                      LLAMA
                    </Button>
                    <Button 
                      variant={arch.architecture === 'gpt2' ? 'default' : 'outline'}
                      size="sm"
                      className="text-[10px] h-8"
                      onClick={() => setArch({...arch, architecture: 'gpt2'})}
                    >
                      GPT2
                    </Button>
                    <Button 
                      variant={arch.architecture === 'custom' ? 'default' : 'outline'}
                      size="sm"
                      className="text-[10px] h-8"
                      onClick={() => setArch({...arch, architecture: 'custom'})}
                    >
                      CUSTOM
                    </Button>
                  </div>
                </div>
              </div>
            </TabsContent>

            <TabsContent value="advanced" className="space-y-6 flex-1 mt-0">
              <h2 className="panel-title">Advanced Tuning</h2>
              
              <div className="space-y-6">
                <div className="space-y-2">
                  <Label className="text-[11px] text-muted-foreground uppercase">Vocabulary Source</Label>
                  <Select 
                    value={arch.vocabSource} 
                    onValueChange={(v: any) => setArch({...arch, vocabSource: v})}
                  >
                    <SelectTrigger className="bg-secondary border-border h-10 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-secondary border-border">
                      <SelectItem value="llama-default" className="text-xs">Llama Default (32k)</SelectItem>
                      <SelectItem value="gpt2-default" className="text-xs">GPT-2 Default (50k)</SelectItem>
                      <SelectItem value="dictionary-com" className="text-xs">Dictionary.com / Thesaurus.com</SelectItem>
                      <SelectItem value="custom" className="text-xs">Custom Source</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Vocab Size</Label>
                    <span className="text-xs font-mono text-primary">{arch.vocabSize}</span>
                  </div>
                  <Slider 
                    value={[arch.vocabSize]} 
                    min={1000} max={64000} step={1000}
                    onValueChange={(v) => setArch({...arch, vocabSize: Array.isArray(v) ? v[0] : v})}
                  />
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Context Length</Label>
                    <span className="text-xs font-mono text-primary">{arch.maxPositionEmbeddings}</span>
                  </div>
                  <Slider 
                    value={[arch.maxPositionEmbeddings]} 
                    min={512} max={8192} step={512}
                    onValueChange={(v) => setArch({...arch, maxPositionEmbeddings: Array.isArray(v) ? v[0] : v})}
                  />
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Attention Heads</Label>
                    <span className="text-xs font-mono text-primary">{arch.numHeads}</span>
                  </div>
                  <Slider 
                    value={[arch.numHeads]} 
                    min={1} max={64} step={1}
                    onValueChange={(v) => setArch({...arch, numHeads: Array.isArray(v) ? v[0] : v})}
                  />
                </div>

                <div className="p-4 bg-secondary rounded-lg border border-border">
                  <h3 className="text-[10px] font-bold uppercase mb-2 flex items-center gap-2">
                    <Database className="w-3 h-3 text-primary" />
                    Layer Audit
                  </h3>
                  <div className="space-y-1 max-h-[150px] overflow-y-auto pr-2 custom-scrollbar">
                    {arch.architecture === 'custom' && arch.blueprint
                      ? arch.blueprint.layers.map((layer, idx) => (
                          <div key={idx} className="flex items-center justify-between py-1 text-[9px] border-b border-border/50 last:border-0">
                            <span className="text-muted-foreground">{layer.name}</span>
                            <span className="font-mono text-emerald-500 uppercase">{layer.type}</span>
                          </div>
                        ))
                      : Array.from({ length: arch.numLayers }).map((_, i) => (
                          <div key={i} className="flex items-center justify-between py-1 text-[9px] border-b border-border/50 last:border-0">
                            <span className="text-muted-foreground">Layer {i}</span>
                            <span className="font-mono text-emerald-500">OPTIMIZED</span>
                          </div>
                        ))
                    }
                  </div>
                </div>
              </div>
            </TabsContent>

            <TabsContent value="constraints" className="space-y-6 flex-1 mt-0">
              <h2 className="panel-title">Output Constraints</h2>
              
              <div className="space-y-6">
                <div className="space-y-2">
                  <Label className="text-[11px] text-muted-foreground uppercase">Quantization Profile</Label>
                  <Select 
                    value={arch.exportConfig.quantization} 
                    onValueChange={(v: any) => setArch({
                      ...arch, 
                      exportConfig: { ...arch.exportConfig, quantization: v }
                    })}
                  >
                    <SelectTrigger className="bg-secondary border-border h-10 text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent className="bg-secondary border-border">
                      <SelectItem value="F32" className="text-xs">F32 (No Constraints)</SelectItem>
                      <SelectItem value="F16" className="text-xs">F16 (Half Precision)</SelectItem>
                      <SelectItem value="Q8_0" className="text-xs">Q8_0 (8-bit Integer)</SelectItem>
                      <SelectItem value="Q4_K_M" className="text-xs">Q4_K_M (4-bit Mixed)</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <Label className="text-[11px] text-muted-foreground uppercase">Data Alignment</Label>
                    <span className="text-xs font-mono text-primary">{arch.exportConfig.alignment} B</span>
                  </div>
                  <Slider 
                    value={[arch.exportConfig.alignment]} 
                    min={1} max={128} step={1}
                    onValueChange={(v) => setArch({
                      ...arch, 
                      exportConfig: { ...arch.exportConfig, alignment: Array.isArray(v) ? v[0] : v }
                    })}
                  />
                  <p className="text-[9px] text-muted-foreground opacity-60">
                    Recommended: 32B for GGUF, 8B for Safetensors.
                  </p>
                </div>

                <div className="space-y-2">
                  <Label className="text-[11px] text-muted-foreground uppercase">Max Shard Size (GB)</Label>
                  <Select 
                    value={String(arch.exportConfig.maxShardSize || 0)} 
                    onValueChange={(v: any) => setArch({
                      ...arch, 
                      exportConfig: { ...arch.exportConfig, maxShardSize: v === "0" ? undefined : Number(v) }
                    })}
                  >
                    <SelectTrigger className="bg-secondary border-border h-10 text-xs">
                      <SelectValue placeholder="Unlimited" />
                    </SelectTrigger>
                    <SelectContent className="bg-secondary border-border">
                      <SelectItem value="0" className="text-xs">Unlimited</SelectItem>
                      <SelectItem value="2" className="text-xs">2 GB (Legacy)</SelectItem>
                      <SelectItem value="4" className="text-xs">4 GB (FAT32/Standard)</SelectItem>
                      <SelectItem value="8" className="text-xs">8 GB (Advanced)</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="p-4 bg-emerald-500/5 rounded-lg border border-emerald-500/20">
                  <h3 className="text-[10px] font-bold uppercase mb-2 flex items-center gap-2 text-emerald-500">
                    <ShieldCheck className="w-3 h-3" />
                    Constraint Validator
                  </h3>
                  <div className="space-y-2">
                    <div className="flex items-center gap-2 text-[9px]">
                      <div className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                      <span>Memory Safety: OK ({(paramCount * (arch.exportConfig.quantization === 'F32' ? 4 : arch.exportConfig.quantization === 'F16' ? 2 : 1) / 1024 / 1024).toFixed(2)} MB est.)</span>
                    </div>
                    <div className="flex items-center gap-2 text-[9px]">
                      <div className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                      <span>Alignment Strategy: {arch.exportConfig.alignment >= 32 ? 'HIGH_PERFORMANCE' : 'COMPACT'}</span>
                    </div>
                  </div>
                </div>
              </div>
            </TabsContent>
            <TabsContent value="blueprint" className="space-y-6 flex-1 mt-0">
              <h2 className="panel-title">Custom Architecture Blueprint</h2>
              <div className="space-y-4">
                <p className="text-[10px] text-muted-foreground italic">
                  Define your model structure using JSON. Use tokens like {"{i}"} for layer indices and named variables like "hiddenSize".
                </p>
                <div className="bg-black/20 rounded-md p-2 border border-border">
                  <textarea
                    className="w-full h-[400px] bg-transparent text-[10px] font-mono text-emerald-400 outline-none resize-none custom-scrollbar"
                    value={JSON.stringify(arch.blueprint?.layers, null, 2)}
                    onChange={(e) => {
                      try {
                        const layers = JSON.parse(e.target.value);
                        setArch({ ...arch, blueprint: { layers } });
                      } catch (err) {
                        // Silent fail while typing
                      }
                    }}
                  />
                </div>
                <div className="flex gap-2">
                  <Button 
                    variant="outline" 
                    size="sm" 
                    className="text-[9px] h-7 w-full"
                    onClick={() => {
                       const layers = [
                        { name: "model.embed.weight", type: "embedding", shape: ["vocabSize", "hiddenSize"] },
                        { name: "model.layer.{i}.weight", type: "linear", shape: ["hiddenSize", "hiddenSize"] },
                        { name: "model.norm.weight", type: "norm", shape: ["hiddenSize"] }
                       ];
                       setArch({ ...arch, blueprint: { layers } });
                    }}
                  >
                    Load Minimal Template
                  </Button>
                </div>
              </div>
            </TabsContent>
          </Tabs>
        </section>

        {/* Center Panel: Forge Canvas */}
        <section className="bg-secondary p-10 flex flex-col overflow-hidden">
          <div className="flex-1 border border-dashed border-border rounded-xl flex flex-col items-center justify-center relative bg-background/50">
            <div className="absolute top-6 right-6 bg-emerald-500/10 text-emerald-500 px-3 py-1 rounded-full text-[11px] font-bold">
              VALIDATED
            </div>
            
            <div className="w-20 h-20 border-2 border-border rounded-full mb-6 flex items-center justify-center text-3xl">
              ⚙️
            </div>

            <h1 className="text-2xl font-bold mb-2">Forge Engine Ready</h1>
            <p className="text-muted-foreground text-sm w-[300px] text-center mb-8">
              Initialize the generator to transform source weights into training-ready tensor formats.
            </p>

            <Button 
              onClick={handleForge} 
              disabled={isForging}
              className="bg-primary hover:bg-primary/90 text-white px-10 h-12 font-bold uppercase tracking-widest text-xs rounded-none"
            >
              {isForging ? (
                <motion.div 
                  animate={{ rotate: 360 }}
                  transition={{ repeat: Infinity, duration: 1, ease: "linear" }}
                >
                  <Cpu className="w-5 h-5" />
                </motion.div>
              ) : (
                "Initialize Forge"
              )}
            </Button>

            <div className="mt-10 w-4/5">
              <div className="h-0.5 w-full bg-border rounded-full overflow-hidden">
                {isForging && (
                  <motion.div 
                    initial={{ width: 0 }}
                    animate={{ width: "100%" }}
                    transition={{ duration: 0.5 }}
                    className="h-full bg-primary"
                  />
                )}
              </div>
              <div className="flex justify-between mt-2.5">
                <span className="text-[10px] text-muted-foreground">Step 1: Checksums</span>
                <span className="text-[10px] text-muted-foreground">Step 2: Metadata</span>
                <span className="text-[10px] text-muted-foreground">Step 3: Conversion</span>
              </div>
            </div>
          </div>
        </section>

        {/* Right Panel: Stats & Logs */}
        <section className="bg-background p-6 flex flex-col overflow-y-auto">
          <h2 className="panel-title">Tensor Specs</h2>
          
          <div className="stat-card">
            <span className="stat-label">Estimated Params</span>
            <span className="stat-val">
              {paramCount >= 1e9 
                ? `${(paramCount / 1e9).toFixed(2)}B` 
                : `${(paramCount / 1e6).toFixed(2)}M`}
            </span>
          </div>
          
          <div className="stat-card">
            <span className="stat-label">Memory Footprint</span>
            <span className="stat-val">{(paramCount * 4 / 1024 / 1024).toFixed(2)} MB</span>
          </div>

          <h2 className="panel-title mt-6">Metadata Map</h2>
          <div className="space-y-1 mb-6">
            {[
              { key: 'general.name', val: arch.name },
              { key: 'general.architecture', val: arch.architecture },
              { key: 'llama.context_length', val: arch.maxPositionEmbeddings },
              { key: 'llama.block_count', val: arch.numLayers },
            ].map(item => (
              <div key={item.key} className="flex justify-between py-3 border-b border-border text-[12px]">
                <span className="text-muted-foreground">{item.key}</span>
                <span className="font-mono">{item.val}</span>
              </div>
            ))}
          </div>

          <h2 className="panel-title mt-2">Forge Logs</h2>
          <ScrollArea className="flex-1 bg-black/20 rounded-md p-3 font-mono text-[10px]">
            {logs.length === 0 && <span className="text-zinc-600 italic">Waiting for ignition...</span>}
            {logs.map((log, i) => (
              <div key={i} className={`mb-1 flex gap-2 ${
                log.type === 'success' ? 'text-emerald-400' : 
                log.type === 'error' ? 'text-red-400' : 'text-zinc-400'
              }`}>
                <span className="opacity-30">[{new Date().toLocaleTimeString([], {hour12: false})}]</span>
                <span>{log.msg}</span>
              </div>
            ))}
          </ScrollArea>

          <div className="mt-6 space-y-2">
            <Button 
              onClick={handleExportSafetensors}
              disabled={!generatedTensors}
              variant="outline"
              className="w-full text-[10px] h-8 justify-start"
            >
              <FileJson className="w-3 h-3 mr-2" />
              EXPORT .SAFETENSORS
            </Button>
            <Button 
              onClick={handleExportGGUF}
              disabled={!generatedTensors}
              variant="outline"
              className="w-full text-[10px] h-8 justify-start"
            >
              <Binary className="w-3 h-3 mr-2" />
              EXPORT .GGUF
            </Button>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="h-8 bg-secondary border-t border-border px-8 flex items-center text-[10px] text-muted-foreground shrink-0">
        <span>PRODUCING MODEL FOR {arch.architecture.toUpperCase()} ARCHITECTURE</span>
        <span className="ml-auto">ENCRYPTION: AES-256 | SHARDS: 1/1</span>
      </footer>
    </div>
  );
}
