import React, { useState, useEffect } from 'react';
import {
  Filter,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  Database,
  Sparkles,
  Download,
  RotateCcw,
  Sliders,
  FileCheck,
  Check
} from 'lucide-react';
import { DatasetsAPI, ReportsAPI } from '../services/api';
import { DatasetSummary, CleanStepOptions, CleaningResult } from '../types';

interface DataCleaningProps {
  onNavigate: (page: string) => void;
}

export const DataCleaning: React.FC<DataCleaningProps> = ({ onNavigate }) => {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [dataset, setDataset] = useState<DatasetSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [cleaning, setCleaning] = useState<boolean>(false);
  const [result, setResult] = useState<CleaningResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>('');

  // Options corresponding directly to the 8 steps in Reference Image 1
  const [options, setOptions] = useState<CleanStepOptions>({
    handle_missing: true,
    missing_strategy: 'drop',
    handle_duplicates: true,
    duplicate_subset: 'text_only',
    handle_outliers: true,
    min_char_length: 5,
    max_char_length: 4000,
    remove_outliers: false,
    normalize_whitespace: true,
    remove_html: true,
    lowercase: false,
    remove_urls: true,
    preserve_punctuation: true,
    encode_labels: true,
    text_column: '',
    target_column: '',
  });

  const loadData = async () => {
    setLoading(true);
    try {
      const list = await DatasetsAPI.list();
      setDatasets(list);
      if (list.length > 0) {
        const id = selectedId || list[0].id;
        setSelectedId(id);
        const data = await DatasetsAPI.get(id);
        setDataset(data);
        setOptions((prev) => ({
          ...prev,
          text_column: data.text_column || data.columns[1] || data.columns[0],
          target_column: data.target_column || data.columns[0],
        }));
      }
    } catch (err: any) {
      setErrorMsg('Failed to fetch dataset');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [selectedId]);

  const handleRunCleaning = async () => {
    if (!selectedId) return;
    setCleaning(true);
    setErrorMsg('');
    try {
      const res = await DatasetsAPI.clean(selectedId, options);
      setResult(res);
      // Refresh current dataset
      const updated = await DatasetsAPI.get(selectedId);
      setDataset(updated);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Data cleaning pipeline failed.');
    } finally {
      setCleaning(false);
    }
  };

  const stepsReference = [
    { num: 1, title: 'LOAD DATA', desc: 'Import dataset & verify column headers' },
    { num: 2, title: 'EXPLORE DATA', desc: 'Summary stats, data types & value distribution' },
    { num: 3, title: 'HANDLE MISSING', desc: 'Drop null/empty text records & missing targets' },
    { num: 4, title: 'REMOVE DUPLICATES', desc: 'Eliminate duplicate rows to avoid train/test leakage' },
    { num: 5, title: 'HANDLE OUTLIERS', desc: 'Flag or cap text length extremes (IQR / Char bounds)' },
    { num: 6, title: 'ENCODE CATEGORICAL', desc: 'Map target categories to zero-indexed integers' },
    { num: 7, title: 'SCALE NUMERICAL', desc: 'NLP Domain: Word tokens preserved, discrete embedding' },
    { num: 8, title: 'FINAL CHECK', desc: 'Recheck summary stats, validate & export clean dataset' },
  ];

  return (
    <div className="space-y-6">
      {/* Top Banner with Reference Image 1 Steps */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4 pb-3 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-bold text-amber-600 bg-amber-50 px-2 py-0.5 rounded border border-amber-200 uppercase">
                Reference Image 1 Workflow
              </span>
              <h3 className="text-sm font-bold text-slate-900">8-Step NLP Data Preparation Pipeline</h3>
            </div>
            <p className="text-xs text-slate-500 mt-0.5">
              Follows academic standard: Clean data leads to meaningful visualizations and superior model transfer.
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
                    {d.name} {d.is_cleaned ? '(Cleaned)' : ''}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {/* 8 Process Steps Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2">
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

      {errorMsg && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-xs flex items-center space-x-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Interactive Pipeline Controls Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Cleaning Controls Configuration Form */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-5">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100">
            <div>
              <h4 className="text-sm font-bold text-slate-900">Pipeline Step Parameters</h4>
              <p className="text-xs text-slate-500">Configure each preprocessing and cleaning rule</p>
            </div>
            <button
              onClick={handleRunCleaning}
              disabled={cleaning}
              className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg flex items-center space-x-1.5 transition-colors shadow-sm disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{cleaning ? 'Executing Pipeline...' : 'Run Data Cleaning Pipeline'}</span>
            </button>
          </div>

          <div className="space-y-4 text-xs">
            {/* Step 3: Missing Values */}
            <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-800">Step 3: Handle Missing Values</span>
                <label className="relative inline-flex items-center cursor-pointer">
                  <input
                    type="checkbox"
                    checked={options.handle_missing}
                    onChange={(e) => setOptions({ ...options, handle_missing: e.target.checked })}
                    className="sr-only peer"
                  />
                  <div className="w-8 h-4 bg-slate-200 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-slate-300 after:border after:rounded-full after:h-3 after:w-3 after:transition-all peer-checked:bg-blue-600"></div>
                </label>
              </div>
              <p className="text-[11px] text-slate-500">
                Removes records missing text content or target labels. Guarantees no artificial labels are fabricated.
              </p>
            </div>

            {/* Step 4: Duplicate Records */}
            <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-800">Step 4: Remove Duplicates (Leakage Prevention)</span>
                <label className="relative inline-flex items-center cursor-pointer">
                  <input
                    type="checkbox"
                    checked={options.handle_duplicates}
                    onChange={(e) => setOptions({ ...options, handle_duplicates: e.target.checked })}
                    className="sr-only peer"
                  />
                  <div className="w-8 h-4 bg-slate-200 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-slate-300 after:border after:rounded-full after:h-3 after:w-3 after:transition-all peer-checked:bg-blue-600"></div>
                </label>
              </div>
              <p className="text-[11px] text-slate-500">
                Deduplicates text inputs so that validation and test partitions remain completely disjoint.
              </p>
            </div>

            {/* Step 5: Text Preprocessing & Outliers */}
            <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 space-y-3">
              <span className="font-bold text-slate-800 block">Step 5: NLP Text Normalization & Outliers</span>
              <div className="grid grid-cols-2 gap-3">
                <label className="flex items-center space-x-2 text-slate-700">
                  <input
                    type="checkbox"
                    checked={options.normalize_whitespace}
                    onChange={(e) => setOptions({ ...options, normalize_whitespace: e.target.checked })}
                    className="rounded text-blue-600"
                  />
                  <span>Normalize Whitespace / Unicode</span>
                </label>
                <label className="flex items-center space-x-2 text-slate-700">
                  <input
                    type="checkbox"
                    checked={options.remove_html}
                    onChange={(e) => setOptions({ ...options, remove_html: e.target.checked })}
                    className="rounded text-blue-600"
                  />
                  <span>Strip HTML Tags & Entities</span>
                </label>
                <label className="flex items-center space-x-2 text-slate-700">
                  <input
                    type="checkbox"
                    checked={options.remove_urls}
                    onChange={(e) => setOptions({ ...options, remove_urls: e.target.checked })}
                    className="rounded text-blue-600"
                  />
                  <span>Remove Web URLs</span>
                </label>
                <label className="flex items-center space-x-2 text-slate-700">
                  <input
                    type="checkbox"
                    checked={options.preserve_punctuation}
                    onChange={(e) => setOptions({ ...options, preserve_punctuation: e.target.checked })}
                    className="rounded text-blue-600"
                  />
                  <span className="font-medium text-blue-700">Preserve Punctuation (NLP syntax)</span>
                </label>
              </div>

              <div className="pt-2 border-t border-slate-200/80 flex items-center space-x-4">
                <span className="text-slate-700 font-medium">Text Length Bounds:</span>
                <div className="flex items-center space-x-2">
                  <span className="text-slate-500 text-[11px]">Min:</span>
                  <input
                    type="number"
                    value={options.min_char_length}
                    onChange={(e) => setOptions({ ...options, min_char_length: Number(e.target.value) })}
                    className="w-16 bg-white border border-slate-300 rounded px-2 py-1 text-xs"
                  />
                  <span className="text-slate-500 text-[11px]">Max:</span>
                  <input
                    type="number"
                    value={options.max_char_length}
                    onChange={(e) => setOptions({ ...options, max_char_length: Number(e.target.value) })}
                    className="w-20 bg-white border border-slate-300 rounded px-2 py-1 text-xs"
                  />
                  <span className="text-slate-400 text-[10px]">chars</span>
                </div>
              </div>
            </div>

            {/* Step 6 & 7: Categorical Encoding & Scaling */}
            <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 space-y-2">
              <span className="font-bold text-slate-800 block">Step 6 & 7: Categorical Encoding & NLP Scaling Logic</span>
              <p className="text-[11px] text-slate-600 leading-relaxed">
                <strong className="text-slate-800">Categorical Target Encoding:</strong> Encodes target classes to contiguous integer IDs [0, C-1] required for PyTorch CrossEntropyLoss.
              </p>
              <p className="text-[11px] text-emerald-700 bg-emerald-50/80 p-2 rounded border border-emerald-200 leading-relaxed">
                <strong className="text-emerald-900">NLP Domain Adaptation:</strong> Continuous numerical feature scaling (StandardScaler/MinMax) is intelligently bypassed for raw text token sequences, preserving discrete vocabulary token IDs and transformer positional embeddings.
              </p>
            </div>
          </div>
        </div>

        {/* Cleaning Pipeline Execution Summary Card */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100 mb-4">
              <h4 className="text-sm font-bold text-slate-900">Cleaning Log & Statistics</h4>
              {result && (
                <span className="text-[10px] font-bold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                  COMPLETED
                </span>
              )}
            </div>

            {result ? (
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200">
                    <span className="text-[10px] text-slate-500 font-semibold uppercase">Original Rows</span>
                    <div className="text-base font-bold text-slate-900">{result.original_row_count.toLocaleString()}</div>
                  </div>
                  <div className="bg-emerald-50 p-2.5 rounded-lg border border-emerald-200">
                    <span className="text-[10px] text-emerald-600 font-semibold uppercase">Cleaned Rows</span>
                    <div className="text-base font-bold text-emerald-900">{result.cleaned_row_count.toLocaleString()}</div>
                  </div>
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200">
                    <span className="text-[10px] text-slate-500 font-semibold uppercase">Duplicates Dropped</span>
                    <div className="text-base font-bold text-slate-900">{result.duplicates_removed}</div>
                  </div>
                  <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-200">
                    <span className="text-[10px] text-slate-500 font-semibold uppercase">Missing Dropped</span>
                    <div className="text-base font-bold text-slate-900">{result.missing_removed}</div>
                  </div>
                </div>

                {/* Console Log Stream */}
                <div>
                  <span className="text-[11px] font-semibold text-slate-700 block mb-1">Execution Steps History:</span>
                  <div className="bg-slate-900 text-slate-200 font-mono text-[10px] p-3 rounded-lg max-h-48 overflow-y-auto space-y-1">
                    {result.cleaning_log.map((log, idx) => (
                      <div key={idx} className="flex items-start space-x-1.5">
                        <span className="text-emerald-400">✓</span>
                        <span>{log}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="pt-2 flex flex-col gap-2">
                  <a
                    href={ReportsAPI.downloadCleanedDatasetUrl(result.cleaned_dataset_id)}
                    className="w-full bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold py-2 px-3 rounded-lg flex items-center justify-center space-x-1.5 transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Download Cleaned Dataset CSV</span>
                  </a>
                  <button
                    onClick={() => onNavigate('visualizations')}
                    className="w-full bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold py-2 px-3 rounded-lg flex items-center justify-center space-x-1.5 transition-colors"
                  >
                    <span>Proceed to Data Visualizations →</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="text-center py-12 px-4">
                <FileCheck className="w-10 h-10 text-slate-300 mx-auto mb-2" />
                <p className="text-xs font-semibold text-slate-700">No cleaning pipeline run yet</p>
                <p className="text-[11px] text-slate-400 mt-1 max-w-xs mx-auto">
                  Click "Run Data Cleaning Pipeline" to execute the 8-step sequence and save the clean working dataset.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
