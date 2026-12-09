import React, { useState, useEffect } from 'react';
import {
  Settings,
  Cpu,
  ShieldCheck,
  HardDrive,
  Database,
  Terminal,
  Layers,
  CheckCircle2,
  AlertCircle
} from 'lucide-react';
import { ModelsAPI } from '../services/api';
import { HardwareInfo, FoundationModelInfo } from '../types';

export const SettingsPage: React.FC = () => {
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [models, setModels] = useState<FoundationModelInfo[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    Promise.all([ModelsAPI.hardware(), ModelsAPI.list()])
      .then(([hw, mList]) => {
        setHardware(hw);
        setModels(mList);
        setLoading(false);
      })
      .catch((err) => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div className="flex items-center space-x-2">
          <span className="text-xs font-bold text-slate-700 bg-slate-100 px-2 py-0.5 rounded border border-slate-200 uppercase">
            Module 10
          </span>
          <h3 className="text-sm font-bold text-slate-900">System Environment & Runtime Diagnostics</h3>
        </div>
        <p className="text-xs text-slate-500 mt-0.5">
          Local compute acceleration, PyTorch CUDA drivers, Hugging Face model registry, and project parameters.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Hardware & Compute Acceleration Card */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex items-center space-x-2 pb-3 border-b border-slate-100">
            <Cpu className="w-4 h-4 text-blue-600" />
            <h4 className="text-sm font-bold text-slate-900">Compute & Acceleration</h4>
          </div>

          {hardware ? (
            <div className="space-y-3 text-xs">
              <div className="flex justify-between py-1.5 border-b border-slate-100">
                <span className="text-slate-500">Acceleration Backend:</span>
                <span className="font-mono font-bold text-slate-800">
                  {hardware.cuda_available ? 'NVIDIA CUDA (Enabled)' : 'CPU Only'}
                </span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-slate-100">
                <span className="text-slate-500">Device Name:</span>
                <span className="font-bold text-slate-800">{hardware.device_name}</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-slate-100">
                <span className="text-slate-500">Dedicated VRAM:</span>
                <span className="font-mono font-bold text-slate-800">
                  {hardware.cuda_available ? `${hardware.total_memory_mb} MB` : 'N/A'}
                </span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-slate-100">
                <span className="text-slate-500">Recommended Batch Size:</span>
                <span className="font-mono text-slate-800">{hardware.recommended_batch_size}</span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-slate-500">FP16 Mixed Precision:</span>
                <span className="font-mono text-emerald-600 font-semibold">
                  {hardware.recommended_fp16 ? 'Supported (Fast)' : 'Disabled'}
                </span>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-400">Loading hardware telemetry...</p>
          )}
        </div>

        {/* Software Stack & Frameworks Card */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
          <div className="flex items-center space-x-2 pb-3 border-b border-slate-100">
            <ShieldCheck className="w-4 h-4 text-emerald-600" />
            <h4 className="text-sm font-bold text-slate-900">Framework Dependencies</h4>
          </div>

          <div className="space-y-3 text-xs">
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500">Deep Learning Engine:</span>
              <span className="font-mono font-bold text-slate-800">PyTorch 2.x + CUDA</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500">Transformers Library:</span>
              <span className="font-mono text-slate-800">Hugging Face Transformers</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500">Parameter-Efficient Library:</span>
              <span className="font-mono text-purple-700 font-bold">Hugging Face PEFT (LoRA)</span>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <span className="text-slate-500">Backend API:</span>
              <span className="font-mono text-slate-800">FastAPI + Uvicorn Async</span>
            </div>
            <div className="flex justify-between py-1.5">
              <span className="text-slate-500">Persistent Metadata Store:</span>
              <span className="font-mono text-slate-800">SQLite (Local ACID)</span>
            </div>
          </div>
        </div>
      </div>

      {/* Model Architectures Registry */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <h4 className="text-sm font-bold text-slate-900 mb-1">Supported Foundation Models</h4>
        <p className="text-xs text-slate-500 mb-4">Architectural profiles registered in local registry</p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {models.map((m) => (
            <div key={m.id} className="p-4 rounded-xl border border-slate-200 bg-slate-50/50 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-900">{m.name}</span>
                <span className="text-[10px] bg-blue-100 text-blue-800 font-mono px-1.5 py-0.2 rounded font-bold">
                  {m.family}
                </span>
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">{m.description}</p>
              <div className="pt-2 border-t border-slate-200/80 text-[10px] space-y-1 font-mono text-slate-500">
                <div>Total Parameters: {(m.total_params / 1e6).toFixed(1)}M</div>
                <div>LoRA Target Modules: {m.lora_target_modules.join(', ')}</div>
                <div>Max Sequence Length: {m.max_length} tokens</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
