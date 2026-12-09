import React from 'react';
import { Sparkles, Terminal, ShieldCheck, Database, Cpu } from 'lucide-react';
import { HardwareInfo } from '../../types';

interface HeaderProps {
  title: string;
  subtitle: string;
  hardware?: HardwareInfo | null;
}

export const Header: React.FC<HeaderProps> = ({ title, subtitle, hardware }) => {
  return (
    <header className="bg-white border-b border-slate-200 px-8 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4 sticky top-0 z-20">
      <div>
        <h2 className="text-xl font-bold text-slate-900 tracking-tight">{title}</h2>
        <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
      </div>

      <div className="flex items-center space-x-3 text-xs">
        {hardware && (
          <div className="flex items-center space-x-2 bg-slate-100 border border-slate-200 px-3 py-1.5 rounded-lg text-slate-700">
            <Cpu className="w-3.5 h-3.5 text-blue-600" />
            <span className="font-medium">{hardware.device_name}</span>
            {hardware.cuda_available && (
              <span className="bg-emerald-100 text-emerald-800 text-[10px] font-semibold px-1.5 py-0.2 rounded">
                CUDA {hardware.total_memory_mb} MB
              </span>
            )}
          </div>
        )}
        <div className="flex items-center space-x-1.5 bg-blue-50 border border-blue-200 px-3 py-1.5 rounded-lg text-blue-800 font-medium">
          <ShieldCheck className="w-3.5 h-3.5 text-blue-600" />
          <span>PEFT LoRA Enabled</span>
        </div>
      </div>
    </header>
  );
};
