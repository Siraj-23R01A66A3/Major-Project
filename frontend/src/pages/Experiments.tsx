import React, { useState, useEffect } from 'react';
import {
  FlaskConical,
  Award,
  Zap,
  Clock,
  ArrowUpDown,
  Filter,
  CheckCircle2,
  RefreshCw,
  Eye,
  BarChart2
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  Legend
} from 'recharts';
import { ExperimentsAPI } from '../services/api';
import { Experiment } from '../types';

interface ExperimentsProps {
  onNavigate: (page: string) => void;
  onSelectExperiment?: (expId: string) => void;
}

export const Experiments: React.FC<ExperimentsProps> = ({ onNavigate, onSelectExperiment }) => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [comparison, setComparison] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [filterMethod, setFilterMethod] = useState<string>('all');
  const [sortField, setSortField] = useState<string>('created_at');
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  const loadData = async () => {
    setLoading(true);
    try {
      const [list, comp] = await Promise.all([
        ExperimentsAPI.list(),
        ExperimentsAPI.comparison(),
      ]);
      setExperiments(list);
      setComparison(comp);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const filteredExps = experiments.filter((e) => {
    if (filterMethod === 'all') return true;
    return e.method === filterMethod;
  });

  const sortedExps = [...filteredExps].sort((a: any, b: any) => {
    const valA = a[sortField] ?? 0;
    const valB = b[sortField] ?? 0;
    if (valA < valB) return sortAsc ? -1 : 1;
    if (valA > valB) return sortAsc ? 1 : -1;
    return 0;
  });

  const handleSort = (field: string) => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <span className="text-xs font-bold text-purple-600 bg-purple-50 px-2 py-0.5 rounded border border-purple-200 uppercase">
              Module 10
            </span>
            <h3 className="text-sm font-bold text-slate-900">Academic Experiment Comparison Engine</h3>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            Benchmarking LoRA, Classification-Head tuning, and Full Fine-Tuning across minimal sample sizes.
          </p>
        </div>

        <div className="flex items-center space-x-3 text-xs">
          <div className="flex items-center space-x-1.5">
            <Filter className="w-3.5 h-3.5 text-slate-400" />
            <select
              value={filterMethod}
              onChange={(e) => setFilterMethod(e.target.value)}
              className="bg-slate-50 border border-slate-300 rounded px-2.5 py-1 text-xs text-slate-800"
            >
              <option value="all">All Methods</option>
              <option value="lora">LoRA PEFT</option>
              <option value="head_tuning">Head Tuning</option>
              <option value="full_finetune">Full Fine-Tune</option>
            </select>
          </div>
          <button
            onClick={loadData}
            className="p-1.5 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-600"
            title="Refresh experiments"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Comparison Charts */}
      {comparison && comparison.completed_experiments > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Chart 1: Parameter Efficiency Comparison */}
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h4 className="text-sm font-bold text-slate-900">Trainable vs Frozen Parameters</h4>
                <p className="text-xs text-slate-500">PEFT architectural footprint comparison</p>
              </div>
              <span className="text-[10px] font-semibold bg-purple-50 text-purple-700 px-2 py-0.5 rounded border border-purple-200">
                Log Scale / Absolute
              </span>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparison.param_efficiency} margin={{ top: 10, right: 10, left: 10, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                    formatter={(val: any, name: any, item: any) => [
                      `${val.toLocaleString()} (${item.payload.trainable_pct}% trainable)`,
                      'Trainable Params',
                    ]}
                  />
                  <Bar dataKey="trainable" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Chart 2: Training Duration Comparison */}
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h4 className="text-sm font-bold text-slate-900">Training Wall-Clock Time (Seconds)</h4>
                <p className="text-xs text-slate-500">Computational cost by fine-tuning approach</p>
              </div>
              <span className="text-[10px] font-semibold bg-emerald-50 text-emerald-700 px-2 py-0.5 rounded border border-emerald-200">
                Duration (s)
              </span>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={comparison.duration_chart} margin={{ top: 10, right: 10, left: 10, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                    formatter={(val: any) => [`${val} seconds`, 'Duration']}
                  />
                  <Bar dataKey="duration_seconds" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Experiments Main Data Table */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
          <div>
            <h4 className="text-sm font-bold text-slate-900">Logged Experiments Registry</h4>
            <p className="text-xs text-slate-500">Persistent database of all executed runs and test evaluations</p>
          </div>
          <span className="text-xs font-semibold text-slate-600 bg-slate-100 px-2.5 py-1 rounded">
            {sortedExps.length} Experiments
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <th className="py-2.5 px-3">Experiment Name</th>
                <th className="py-2.5 px-3">Model</th>
                <th className="py-2.5 px-3">Method</th>
                <th className="py-2.5 px-3">Train Samples</th>
                <th
                  onClick={() => handleSort('trainable_percentage')}
                  className="py-2.5 px-3 cursor-pointer hover:text-purple-600"
                >
                  <div className="flex items-center space-x-1">
                    <span>Trainable %</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort('test_macro_f1')}
                  className="py-2.5 px-3 cursor-pointer hover:text-purple-600"
                >
                  <div className="flex items-center space-x-1">
                    <span>Test Macro F1</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th
                  onClick={() => handleSort('test_accuracy')}
                  className="py-2.5 px-3 cursor-pointer hover:text-purple-600"
                >
                  <div className="flex items-center space-x-1">
                    <span>Test Accuracy</span>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th className="py-2.5 px-3">Duration</th>
                <th className="py-2.5 px-3">Status</th>
                <th className="py-2.5 px-3">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedExps.length > 0 ? (
                sortedExps.map((exp) => (
                  <tr key={exp.id} className="hover:bg-slate-50/60 transition-colors">
                    <td className="py-2.5 px-3 font-semibold text-slate-900 truncate max-w-xs">{exp.name}</td>
                    <td className="py-2.5 px-3 font-mono text-slate-600">{exp.base_model}</td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`font-semibold px-2 py-0.5 rounded text-[10px] uppercase ${
                          exp.method === 'lora'
                            ? 'bg-purple-100 text-purple-800'
                            : exp.method === 'head_tuning'
                            ? 'bg-blue-100 text-blue-800'
                            : 'bg-indigo-100 text-indigo-800'
                        }`}
                      >
                        {exp.method}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-700">
                      {exp.train_sample_size ? `${exp.train_sample_size} examples` : 'Full (~70%)'}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-800">
                      {exp.trainable_percentage !== null && exp.trainable_percentage !== undefined
                        ? `${exp.trainable_percentage}%`
                        : '—'}
                    </td>
                    <td className="py-2.5 px-3 font-mono font-bold text-slate-900">
                      {exp.test_macro_f1 !== null && exp.test_macro_f1 !== undefined
                        ? `${(exp.test_macro_f1 * 100).toFixed(2)}%`
                        : '—'}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-800">
                      {exp.test_accuracy !== null && exp.test_accuracy !== undefined
                        ? `${(exp.test_accuracy * 100).toFixed(2)}%`
                        : '—'}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-500">
                      {exp.training_duration_seconds ? `${exp.training_duration_seconds}s` : '—'}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                          exp.status === 'completed'
                            ? 'bg-emerald-100 text-emerald-800'
                            : exp.status === 'training'
                            ? 'bg-blue-100 text-blue-800'
                            : 'bg-slate-100 text-slate-600'
                        }`}
                      >
                        {exp.status.toUpperCase()}
                      </span>
                    </td>
                    <td className="py-2.5 px-3">
                      <button
                        onClick={() => {
                          if (onSelectExperiment) onSelectExperiment(exp.id);
                          onNavigate('evaluation');
                        }}
                        className="bg-slate-900 hover:bg-slate-800 text-white text-[10px] font-semibold px-2.5 py-1 rounded transition-colors"
                      >
                        Evaluate
                      </button>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={10} className="py-8 text-center text-slate-400">
                    No experiments logged yet. Launch a model training job in Model Training.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
