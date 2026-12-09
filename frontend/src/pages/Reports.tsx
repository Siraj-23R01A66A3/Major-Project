import React, { useState, useEffect } from 'react';
import {
  FileText,
  Download,
  Award,
  Sparkles,
  FileCheck,
  CheckCircle2,
  Layers,
  Copy,
  Check
} from 'lucide-react';
import { ExperimentsAPI, ReportsAPI } from '../services/api';
import { Experiment } from '../types';

interface ReportsProps {
  onNavigate: (page: string) => void;
}

export const Reports: React.FC<ReportsProps> = ({ onNavigate }) => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>('');
  const [reportData, setReportData] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    ExperimentsAPI.list().then((list) => {
      const completed = list.filter((e) => e.status === 'completed');
      setExperiments(completed);
      if (completed.length > 0) {
        setSelectedExpId(completed[0].id);
        fetchReport(completed[0].id);
      } else {
        setLoading(false);
      }
    });
  }, []);

  const fetchReport = async (expId: string) => {
    setSelectedExpId(expId);
    setLoading(true);
    try {
      const res = await ReportsAPI.get(expId);
      setReportData(res);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleCopyMarkdown = () => {
    if (!reportData?.report_markdown) return;
    navigator.clipboard.writeText(reportData.report_markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 2500);
  };

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <span className="text-xs font-bold text-blue-600 bg-blue-50 px-2 py-0.5 rounded border border-blue-200 uppercase">
              Module 12
            </span>
            <h3 className="text-sm font-bold text-slate-900">Academic Research Report & Artifact Exports</h3>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            Publication-ready Markdown report, evaluation manifests, confusion matrices, and cleaned datasets.
          </p>
        </div>

        {experiments.length > 0 && (
          <div className="flex items-center space-x-3 text-xs">
            <span className="text-slate-500">Experiment:</span>
            <select
              value={selectedExpId}
              onChange={(e) => fetchReport(e.target.value)}
              className="bg-slate-50 border border-slate-300 rounded-lg px-3 py-1.5 text-xs text-slate-800 font-medium"
            >
              {experiments.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name} ({e.method.toUpperCase()} - {e.base_model})
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {experiments.length === 0 ? (
        <div className="bg-white rounded-xl border border-slate-200 p-12 text-center shadow-sm">
          <FileText className="w-10 h-10 text-slate-300 mx-auto mb-2" />
          <h4 className="text-sm font-bold text-slate-800">No Experiment Reports Available</h4>
          <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
            Run and evaluate an experiment in Model Training to generate an academic report.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Downloadable Artifacts Cards (4 Cols) */}
          <div className="lg:col-span-4 space-y-4">
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
              <h4 className="text-sm font-bold text-slate-900 pb-2 border-b border-slate-100">
                Downloadable Artifacts
              </h4>

              <div className="space-y-3">
                {/* Artifact 1: Markdown Report */}
                {selectedExpId && (
                  <a
                    href={ReportsAPI.downloadReportUrl(selectedExpId)}
                    className="p-3 rounded-lg border border-slate-200 bg-slate-50 hover:bg-blue-50 hover:border-blue-200 transition-colors flex items-center justify-between text-xs block"
                  >
                    <div className="flex items-center space-x-2">
                      <FileText className="w-4 h-4 text-blue-600 shrink-0" />
                      <div>
                        <span className="font-bold text-slate-800 block">Academic Report (.md)</span>
                        <span className="text-[10px] text-slate-400">Complete thesis/paper summary</span>
                      </div>
                    </div>
                    <Download className="w-4 h-4 text-slate-500" />
                  </a>
                )}

                {/* Artifact 2: Confusion Matrix */}
                {selectedExpId && reportData?.confusion_matrix_image && (
                  <a
                    href={ReportsAPI.downloadConfusionMatrixUrl(selectedExpId)}
                    className="p-3 rounded-lg border border-slate-200 bg-slate-50 hover:bg-emerald-50 hover:border-emerald-200 transition-colors flex items-center justify-between text-xs block"
                  >
                    <div className="flex items-center space-x-2">
                      <Layers className="w-4 h-4 text-emerald-600 shrink-0" />
                      <div>
                        <span className="font-bold text-slate-800 block">Confusion Matrix (.png)</span>
                        <span className="text-[10px] text-slate-400">High-resolution visualization</span>
                      </div>
                    </div>
                    <Download className="w-4 h-4 text-slate-500" />
                  </a>
                )}
              </div>
            </div>
          </div>

          {/* Right Column: Markdown Report Document Viewer (8 Cols) */}
          <div className="lg:col-span-8 bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100 mb-4">
              <div>
                <h4 className="text-sm font-bold text-slate-900">Academic Project Report</h4>
                <p className="text-xs text-slate-500">Generated report according to academic research standards</p>
              </div>

              <div className="flex items-center space-x-2">
                <button
                  onClick={handleCopyMarkdown}
                  className="bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center space-x-1 transition-colors"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? 'Copied!' : 'Copy Markdown'}</span>
                </button>
                {selectedExpId && (
                  <a
                    href={ReportsAPI.downloadReportUrl(selectedExpId)}
                    className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center space-x-1 transition-colors shadow-sm"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Download</span>
                  </a>
                )}
              </div>
            </div>

            {reportData?.report_markdown ? (
              <div className="bg-slate-50/70 p-5 rounded-lg border border-slate-200/80 font-mono text-xs text-slate-800 leading-relaxed whitespace-pre-wrap max-h-[600px] overflow-y-auto">
                {reportData.report_markdown}
              </div>
            ) : (
              <div className="py-12 text-center text-slate-400">
                <p className="text-xs">Generating report...</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
