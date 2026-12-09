import React, { useState, useEffect } from 'react';
import {
  Upload,
  Database,
  FileSpreadsheet,
  Check,
  AlertCircle,
  Eye,
  Settings,
  ArrowRight,
  RefreshCw,
  FolderArchive
} from 'lucide-react';
import { DatasetsAPI } from '../services/api';
import { DatasetSummary, DatasetPreview } from '../types';

interface DatasetManagementProps {
  onNavigate: (page: string) => void;
}

export const DatasetManagement: React.FC<DatasetManagementProps> = ({ onNavigate }) => {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [summary, setSummary] = useState<DatasetSummary | null>(null);
  const [preview, setPreview] = useState<DatasetPreview | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [uploading, setUploading] = useState<boolean>(false);
  const [textCol, setTextCol] = useState<string>('');
  const [targetCol, setTargetCol] = useState<string>('');
  const [taskType, setTaskType] = useState<string>('text_classification');
  const [saveSuccess, setSaveSuccess] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const loadDatasets = async (targetId?: string) => {
    setLoading(true);
    try {
      const list = await DatasetsAPI.list();
      setDatasets(list);
      if (list.length > 0) {
        const idToSelect = targetId || selectedDatasetId || list[0].id;
        setSelectedDatasetId(idToSelect);
        await selectDataset(idToSelect);
      }
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to fetch datasets');
    } finally {
      setLoading(false);
    }
  };

  const selectDataset = async (id: string) => {
    setSelectedDatasetId(id);
    try {
      const [sumData, prevData] = await Promise.all([
        DatasetsAPI.get(id),
        DatasetsAPI.preview(id, 15)
      ]);
      setSummary(sumData);
      setPreview(prevData);
      setTextCol(sumData.text_column || (sumData.columns.length > 1 ? sumData.columns[1] : sumData.columns[0]));
      setTargetCol(sumData.target_column || sumData.columns[0]);
      setTaskType(sumData.task_type || 'text_classification');
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to load dataset details');
    }
  };

  useEffect(() => {
    loadDatasets();
  }, []);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const file = e.target.files[0];
    setUploading(true);
    setErrorMsg('');
    try {
      await DatasetsAPI.upload(file);
      await loadDatasets();
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to upload dataset.');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleSaveConfig = async () => {
    if (!selectedDatasetId || !textCol || !targetCol) return;
    try {
      await DatasetsAPI.updateConfig(selectedDatasetId, textCol, targetCol, taskType);
      setSaveSuccess(true);
      setTimeout(() => setSaveSuccess(false), 3000);
      await selectDataset(selectedDatasetId);
    } catch (err: any) {
      setErrorMsg('Failed to update column configuration.');
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Action Bar & Dataset Selector */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-blue-50 text-blue-600 flex items-center justify-center font-bold">
            <Database className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-slate-900">Active Working Dataset</h3>
            <p className="text-xs text-slate-500">Select an existing dataset or upload a new file</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {datasets.length > 0 && (
            <select
              value={selectedDatasetId}
              onChange={(e) => selectDataset(e.target.value)}
              className="bg-slate-50 border border-slate-300 text-slate-900 text-xs rounded-lg px-3 py-2 focus:ring-2 focus:ring-blue-500 focus:outline-none font-medium"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.row_count.toLocaleString()} rows)
                </option>
              ))}
            </select>
          )}

          <label className="cursor-pointer bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg transition-colors inline-flex items-center space-x-2 shadow-sm">
            <Upload className="w-3.5 h-3.5" />
            <span>{uploading ? 'Processing File...' : 'Upload Dataset / ZIP'}</span>
            <input
              type="file"
              accept=".csv,.tsv,.json,.zip,.txt"
              className="hidden"
              onChange={handleFileUpload}
              disabled={uploading}
            />
          </label>
        </div>
      </div>

      {errorMsg && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-xs flex items-center space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      {summary && (
        <div className="space-y-6">
          {/* Metadata Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">File Size</span>
              <div className="text-lg font-bold text-slate-900 mt-1">{summary.file_size_mb} MB</div>
              <span className="text-[10px] text-slate-500">{summary.filename}</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Total Rows</span>
              <div className="text-lg font-bold text-slate-900 mt-1">{summary.row_count.toLocaleString()}</div>
              <span className="text-[10px] text-slate-500">{summary.columns.length} columns</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Cleaning Status</span>
              <div className="mt-1">
                {summary.is_cleaned ? (
                  <span className="inline-flex items-center space-x-1 text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded text-xs font-semibold border border-emerald-200">
                    <Check className="w-3 h-3" />
                    <span>Cleaned</span>
                  </span>
                ) : (
                  <span className="inline-flex items-center space-x-1 text-amber-700 bg-amber-50 px-2 py-0.5 rounded text-xs font-semibold border border-amber-200">
                    <span>Raw Dataset</span>
                  </span>
                )}
              </div>
              <span className="text-[10px] text-slate-500 mt-0.5 block">Pipeline Step 1</span>
            </div>
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Next Step</span>
              <div className="mt-2">
                <button
                  onClick={() => onNavigate('cleaning')}
                  className="bg-slate-900 hover:bg-slate-800 text-white text-[11px] font-semibold px-3 py-1.5 rounded-lg flex items-center space-x-1 transition-colors"
                >
                  <span>Clean Data (Step 3)</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              </div>
            </div>
          </div>

          {/* Column Configuration Settings Card */}
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
            <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
              <div>
                <h4 className="text-sm font-bold text-slate-900">NLP Column Mapping</h4>
                <p className="text-xs text-slate-500">
                  Specify which column contains the natural text and which contains the classification target
                </p>
              </div>
              <button
                onClick={handleSaveConfig}
                className="bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold px-4 py-2 rounded-lg flex items-center space-x-1.5 transition-colors shadow-sm"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{saveSuccess ? 'Configuration Saved!' : 'Save Column Mapping'}</span>
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Text Column (Input for Language Model)
                </label>
                <select
                  value={textCol}
                  onChange={(e) => setTextCol(e.target.value)}
                  className="w-full bg-slate-50 border border-slate-300 rounded-lg px-3 py-2 text-xs text-slate-800 focus:ring-2 focus:ring-blue-500 focus:outline-none"
                >
                  {summary.columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
                <p className="text-[11px] text-slate-400 mt-1">E.g., "Description" or "Title"</p>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Target Label Column
                </label>
                <select
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  className="w-full bg-slate-50 border border-slate-300 rounded-lg px-3 py-2 text-xs text-slate-800 focus:ring-2 focus:ring-blue-500 focus:outline-none"
                >
                  {summary.columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
                <p className="text-[11px] text-slate-400 mt-1">E.g., "Class Index" (1: World, 2: Sports, 3: Business, 4: Sci/Tech)</p>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Task Formulation
                </label>
                <select
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value)}
                  className="w-full bg-slate-50 border border-slate-300 rounded-lg px-3 py-2 text-xs text-slate-800 focus:ring-2 focus:ring-blue-500 focus:outline-none"
                >
                  <option value="text_classification">Multi-Class Text Classification</option>
                  <option value="topic_classification">Topic Classification</option>
                  <option value="sentiment_analysis">Sentiment Analysis</option>
                </select>
                <p className="text-[11px] text-slate-400 mt-1">Determines downstream evaluation metrics</p>
              </div>
            </div>
          </div>

          {/* Column Details Table */}
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
            <h4 className="text-sm font-bold text-slate-900 mb-1">Schema Inspection</h4>
            <p className="text-xs text-slate-500 mb-4">Detailed statistics for every column in the dataset</p>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                    <th className="py-2.5 px-3">Column Name</th>
                    <th className="py-2.5 px-3">Data Type</th>
                    <th className="py-2.5 px-3">Missing Values</th>
                    <th className="py-2.5 px-3">Missing %</th>
                    <th className="py-2.5 px-3">Unique Values</th>
                    <th className="py-2.5 px-3">Sample Values</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {summary.column_details.map((c) => (
                    <tr key={c.name} className="hover:bg-slate-50/50">
                      <td className="py-2.5 px-3 font-semibold text-slate-900 flex items-center space-x-2">
                        <span>{c.name}</span>
                        {c.name === textCol && (
                          <span className="text-[9px] bg-blue-100 text-blue-800 font-bold px-1.5 py-0.2 rounded">
                            TEXT
                          </span>
                        )}
                        {c.name === targetCol && (
                          <span className="text-[9px] bg-purple-100 text-purple-800 font-bold px-1.5 py-0.2 rounded">
                            TARGET
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-600">{c.dtype}</td>
                      <td className="py-2.5 px-3 text-slate-700">{c.missing_count}</td>
                      <td className="py-2.5 px-3">
                        <span className={c.missing_percentage > 0 ? 'text-amber-600 font-semibold' : 'text-slate-500'}>
                          {c.missing_percentage}%
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-slate-700">{c.unique_count.toLocaleString()}</td>
                      <td className="py-2.5 px-3 text-slate-500 font-mono text-[11px] truncate max-w-xs">
                        {c.sample_values.join(', ')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Dataset Preview Table */}
          {preview && (
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">Dataset Records Preview</h4>
                  <p className="text-xs text-slate-500">Showing first {preview.rows.length} rows</p>
                </div>
              </div>

              <div className="overflow-x-auto max-h-96">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold sticky top-0">
                      <th className="py-2 px-3">#</th>
                      {preview.columns.map((col) => (
                        <th key={col} className="py-2 px-3 truncate max-w-xs">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {preview.rows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50/50">
                        <td className="py-2 px-3 text-slate-400 font-mono">{idx + 1}</td>
                        {preview.columns.map((col) => (
                          <td key={col} className="py-2 px-3 text-slate-700 max-w-md truncate">
                            {String(row[col] ?? '')}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
