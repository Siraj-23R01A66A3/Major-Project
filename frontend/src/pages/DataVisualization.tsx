import React, { useState, useEffect } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Legend,
  CartesianGrid
} from 'recharts';
import {
  BarChart3,
  PieChart as PieIcon,
  Download,
  Filter,
  Layers,
  ArrowRight,
  Info,
  Sparkles,
  RefreshCw
} from 'lucide-react';
import { DatasetsAPI } from '../services/api';
import { DatasetSummary } from '../types';

interface DataVisualizationProps {
  onNavigate: (page: string) => void;
}

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899', '#06b6d4'];

export const DataVisualization: React.FC<DataVisualizationProps> = ({ onNavigate }) => {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [vizData, setVizData] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const loadData = async (targetId?: string) => {
    setLoading(true);
    try {
      const list = await DatasetsAPI.list();
      setDatasets(list);
      if (list.length > 0) {
        const id = targetId || selectedId || list[0].id;
        setSelectedId(id);
        const data = await DatasetsAPI.visualizations(id);
        setVizData(data);
      }
    } catch (err: any) {
      setErrorMsg('Failed to load dataset visualization data.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [selectedId]);

  const stepsReference = [
    { num: 1, title: 'DEFINE OBJECTIVE', desc: 'Identify text patterns & class balance' },
    { num: 2, title: 'SELECT DATA', desc: 'Target text & label columns' },
    { num: 3, title: 'CHOOSE CHART TYPE', desc: 'Bar, Donut, Histograms' },
    { num: 4, title: 'DESIGN CHART', desc: 'Readable axes, academic color scale' },
    { num: 5, title: 'PLOT DATA', desc: 'Interactive vector rendering' },
    { num: 6, title: 'ANALYZE & INTERPRET', desc: 'Identify imbalance & outliers' },
    { num: 7, title: 'PRESENT RESULTS', desc: 'Insights for model transfer' },
  ];

  return (
    <div className="space-y-6">
      {/* Reference Image 1 Visualization Header */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4 pb-3 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-bold text-blue-600 bg-blue-50 px-2 py-0.5 rounded border border-blue-200 uppercase">
                Reference Image 1 Workflow
              </span>
              <h3 className="text-sm font-bold text-slate-900">7-Step Data Visualization Pipeline</h3>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              Empirical data exploration across label balance, token lengths, duplicates, and term frequency.
            </p>
          </div>

          {datasets.length > 0 && (
            <div className="flex items-center space-x-2">
              <span className="text-xs text-slate-500">Dataset:</span>
              <select
                value={selectedId}
                onChange={(e) => setSelectedId(e.target.value)}
                className="bg-slate-50 border border-slate-300 text-slate-800 text-xs rounded-lg px-2.5 py-1.5 focus:outline-none focus:ring-2 focus:ring-blue-500 font-medium"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {/* 7 Process Steps Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">
          {stepsReference.map((step) => (
            <div
              key={step.num}
              className="bg-slate-50 border border-slate-200/80 rounded-lg p-2.5 text-center flex flex-col justify-between"
            >
              <div className="w-5 h-5 rounded-full bg-blue-600 text-white text-[10px] font-bold mx-auto mb-1 flex items-center justify-center">
                {step.num}
              </div>
              <h4 className="text-[10px] font-bold text-slate-800 tracking-tight">{step.title}</h4>
              <p className="text-[9px] text-slate-500 mt-1 leading-snug">{step.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {loading && (
        <div className="bg-white p-12 text-center rounded-xl border border-slate-200">
          <RefreshCw className="w-8 h-8 text-blue-600 animate-spin mx-auto mb-2" />
          <p className="text-xs text-slate-500">Computing empirical chart statistics...</p>
        </div>
      )}

      {vizData && !loading && (
        <div className="space-y-6">
          {/* Row 1: Class Distribution & Text Length Histogram */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Chart 1: Class Distribution Bar Chart */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">1. Class Label Distribution</h4>
                  <p className="text-xs text-slate-500">Category frequency count and percentage</p>
                </div>
                <span className="text-[10px] font-semibold bg-blue-50 text-blue-700 px-2 py-0.5 rounded border border-blue-200">
                  {vizData.class_distribution.length} Classes
                </span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={vizData.class_distribution} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                    <XAxis dataKey="class" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                      formatter={(val: any, name: any, item: any) => [
                        `${val.toLocaleString()} (${item.payload.percentage}%)`,
                        'Count',
                      ]}
                    />
                    <Bar dataKey="count" fill="#3b82f6" radius={[4, 4, 0, 0]}>
                      {vizData.class_distribution.map((entry: any, index: number) => (
                        <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Chart 2: Text Length Histogram */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">2. Text Length Distribution</h4>
                  <p className="text-xs text-slate-500">Histogram of character lengths across records</p>
                </div>
                <span className="text-[10px] font-semibold bg-emerald-50 text-emerald-700 px-2 py-0.5 rounded border border-emerald-200">
                  Tokens / Characters
                </span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={vizData.length_histogram} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                    <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                    />
                    <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Row 2: Top Frequent Terms & Text Length By Class */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Chart 3: Top Terms Bar Chart */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">3. Top Frequent Terms (Stopwords Filtered)</h4>
                  <p className="text-xs text-slate-500">Most frequent salient vocabulary in dataset sample</p>
                </div>
                <span className="text-[10px] font-semibold bg-purple-50 text-purple-700 px-2 py-0.5 rounded border border-purple-200">
                  Vocabulary
                </span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={vizData.top_terms.slice(0, 10)} layout="vertical" margin={{ top: 10, right: 20, left: 20, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#f1f5f9" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis dataKey="term" type="category" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                    />
                    <Bar dataKey="frequency" fill="#8b5cf6" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Chart 4: Length Statistics By Category */}
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">4. Mean Text Length by Class</h4>
                  <p className="text-xs text-slate-500">Average character length per category</p>
                </div>
                <span className="text-[10px] font-semibold bg-amber-50 text-amber-700 px-2 py-0.5 rounded border border-amber-200">
                  Per-Class Mean
                </span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={vizData.length_by_class} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                    <XAxis dataKey="class" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#1e293b', borderRadius: '8px', color: '#fff', fontSize: '11px' }}
                      formatter={(val: any) => [`${val} chars`, 'Mean Length']}
                    />
                    <Bar dataKey="mean_length" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Row 3: Next Phase Action Callout */}
          <div className="bg-slate-900 text-white rounded-xl p-6 shadow-sm flex flex-col md:flex-row items-center justify-between gap-4">
            <div>
              <h4 className="text-sm font-bold">Data Visualization Complete</h4>
              <p className="text-xs text-slate-300 mt-1 max-w-xl">
                The dataset displays consistent category distributions and clean text lengths ready for reproducible data splitting and Parameter-Efficient Transfer Learning.
              </p>
            </div>
            <button
              onClick={() => onNavigate('training')}
              className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2.5 rounded-lg flex items-center space-x-2 transition-colors shrink-0 shadow"
            >
              <span>Proceed to Model Training & Data Splitting</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
