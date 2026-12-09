import React from 'react';
import { Check, ChevronRight } from 'lucide-react';

interface WorkflowIndicatorProps {
  currentStepIndex: number; // 0 to 7
  onStepClick?: (stepIndex: number) => void;
}

const STEPS = [
  { id: 'datasets', label: 'Dataset Uploaded', step: 1 },
  { id: 'datasets', label: 'Data Explored', step: 2 },
  { id: 'cleaning', label: 'Data Cleaned', step: 3 },
  { id: 'cleaning', label: 'Data Split', step: 4 },
  { id: 'training', label: 'Model Configured', step: 5 },
  { id: 'training', label: 'Model Trained', step: 6 },
  { id: 'evaluation', label: 'Model Evaluated', step: 7 },
  { id: 'predictions', label: 'Ready for Prediction', step: 8 },
];

export const WorkflowIndicator: React.FC<WorkflowIndicatorProps> = ({ currentStepIndex, onStepClick }) => {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm mb-6">
      <div className="flex items-center justify-between mb-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Academic Research Pipeline Status (Ref: Image 1 & 2)
        </h3>
        <span className="text-xs font-medium text-blue-600 bg-blue-50 px-2 py-0.5 rounded-full border border-blue-200">
          Step {Math.min(currentStepIndex + 1, STEPS.length)} of {STEPS.length}
        </span>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-2">
        {STEPS.map((step, idx) => {
          const isDone = idx < currentStepIndex;
          const isCurrent = idx === currentStepIndex;
          return (
            <div
              key={step.label}
              className={`flex items-center p-2 rounded-lg border text-xs font-medium transition-all ${
                isDone
                  ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                  : isCurrent
                  ? 'bg-blue-50 border-blue-300 text-blue-800 ring-2 ring-blue-500/20'
                  : 'bg-slate-50 border-slate-200 text-slate-500 opacity-75'
              }`}
            >
              <div
                className={`w-5 h-5 rounded-full flex items-center justify-center shrink-0 mr-2 text-[10px] font-bold ${
                  isDone
                    ? 'bg-emerald-600 text-white'
                    : isCurrent
                    ? 'bg-blue-600 text-white animate-pulse'
                    : 'bg-slate-200 text-slate-600'
                }`}
              >
                {isDone ? <Check className="w-3 h-3" /> : step.step}
              </div>
              <span className="truncate">{step.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
