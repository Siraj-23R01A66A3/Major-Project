import React from 'react';
import {
  LayoutDashboard,
  Database,
  Filter,
  BarChart3,
  Cpu,
  FlaskConical,
  CheckCircle2,
  MessageSquareText,
  FileText,
  Settings,
  Sparkles,
  Layers
} from 'lucide-react';

interface SidebarProps {
  currentPage: string;
  onNavigate: (page: string) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ currentPage, onNavigate }) => {
  const menuItems = [
    { id: 'overview', label: '1. Overview', icon: LayoutDashboard },
    { id: 'datasets', label: '2. Dataset Management', icon: Database },
    { id: 'cleaning', label: '3. Data Cleaning', icon: Filter },
    { id: 'visualizations', label: '4. Data Visualization', icon: BarChart3 },
    { id: 'training', label: '5. Model Training', icon: Cpu },
    { id: 'experiments', label: '6. Experiments', icon: FlaskConical },
    { id: 'evaluation', label: '7. Model Evaluation', icon: CheckCircle2 },
    { id: 'predictions', label: '8. Text Prediction', icon: MessageSquareText },
    { id: 'reports', label: '9. Reports & Exports', icon: FileText },
    { id: 'settings', label: '10. Settings & HW', icon: Settings },
  ];

  return (
    <aside className="w-64 bg-slate-900 text-slate-300 flex flex-col shrink-0 border-r border-slate-800 min-h-screen">
      {/* Brand Header */}
      <div className="p-5 border-b border-slate-800/80 bg-slate-950/60 flex items-center space-x-3">
        <div className="w-9 h-9 rounded-lg bg-blue-600 flex items-center justify-center text-white shadow-md shadow-blue-500/20">
          <Layers className="w-5 h-5" />
        </div>
        <div>
          <h1 className="text-sm font-bold text-white tracking-wide uppercase">PETL Research</h1>
          <p className="text-xs text-slate-400">Text Intelligence Lab</p>
        </div>
      </div>

      {/* Navigation Items */}
      <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
        <div className="px-3 py-2 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
          Workflow Pipeline
        </div>
        {menuItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentPage === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={`w-full flex items-center space-x-3 px-3 py-2.5 rounded-lg text-xs font-medium transition-all text-left ${
                isActive
                  ? 'bg-blue-600 text-white shadow-sm shadow-blue-500/30 font-semibold'
                  : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
              }`}
            >
              <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-white' : 'text-slate-400'}`} />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Footer Info */}
      <div className="p-4 border-t border-slate-800/80 bg-slate-950/40 text-[11px] text-slate-400">
        <div className="flex items-center space-x-2 mb-1">
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
          <span className="text-slate-300 font-medium">Local Runtime Active</span>
        </div>
        <p className="text-[10px] text-slate-400">LoRA • Head • Full Fine-Tuning</p>
      </div>
    </aside>
  );
};
