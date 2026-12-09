import React, { useState, useEffect } from 'react';
import {
  MessageSquareText,
  Send,
  Sparkles,
  Download,
  AlertCircle,
  FileSpreadsheet,
  CheckCircle2,
  HelpCircle,
  Cpu,
  Layers
} from 'lucide-react';
import { ExperimentsAPI, PredictionsAPI } from '../services/api';
import { Experiment, PredictionResult } from '../types';

interface TextPredictionProps {
  onNavigate: (page: string) => void;
}

const SAMPLE_TEXTS = [
  {
    title: 'Business / Financial',
    text: 'Wall Street closed higher today as tech shares rallied and investors welcomed stronger than expected quarterly earnings reports from retail firms.',
  },
  {
    title: 'Sci/Tech & Space',
    text: 'NASA announced a new deep space mission to explore ice-covered moons with advanced robotic rovers and quantum telemetry sensors.',
  },
  {
    title: 'Sports & Olympics',
    text: 'The championship match went into extra time as the striker scored a dramatic header in the 92nd minute to secure victory for the national team.',
  },
  {
    title: 'World Affairs & Politics',
    text: 'Delegates from thirty nations gathered in Geneva to sign a landmark international accord addressing humanitarian security and trade tariffs.',
  },
];

export const TextPrediction: React.FC<TextPredictionProps> = ({ onNavigate }) => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>('');
  const [inputText, setInputText] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>('');

  // Batch prediction tab
  const [batchMode, setBatchMode] = useState<boolean>(false);
  const [batchInput, setBatchInput] = useState<string>(
    'Semiconductor manufacturers hit supply bottlenecks amid rising demand for artificial intelligence hardware.\nGovernment ministers hold emergency diplomatic talks to negotiate ceasefire terms in regional conflict.\nEuropean club champions advance to quarterfinals following record shootout.'
  );
  const [batchResults, setBatchResults] = useState<PredictionResult[]>([]);
  const [batchLoading, setBatchLoading] = useState<boolean>(false);

  useEffect(() => {
    ExperimentsAPI.list().then((list) => {
      const completed = list.filter((e) => e.status === 'completed');
      setExperiments(completed);
      if (completed.length > 0) {
        setSelectedExpId(completed[0].id);
      }
    });
  }, []);

  const handlePredictSingle = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedExpId || !inputText.trim()) return;
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await PredictionsAPI.predictSingle(selectedExpId, inputText.trim());
      setResult(res);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Inference failed.');
    } finally {
      setLoading(false);
    }
  };

  const handlePredictBatch = async () => {
    if (!selectedExpId || !batchInput.trim()) return;
    setBatchLoading(true);
    setErrorMsg('');
    try {
      const lines = batchInput.split('\n').filter((l) => l.trim().length > 0);
      const res = await PredictionsAPI.predictBatch(selectedExpId, lines);
      setBatchResults(res.results);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Batch inference failed.');
    } finally {
      setBatchLoading(false);
    }
  };

  const downloadBatchCSV = () => {
    if (batchResults.length === 0) return;
    const header = 'Text,Predicted_Label,Confidence\n';
    const rows = batchResults
      .map(
        (r) =>
          `"${r.text.replace(/"/g, '""')}","${r.predicted_label}",${(r.confidence * 100).toFixed(2)}%`
      )
      .join('\n');
    const blob = new Blob([header + rows], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `predictions_${selectedExpId.slice(0, 8)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeExp = experiments.find((e) => e.id === selectedExpId);

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <span className="text-xs font-bold text-blue-600 bg-blue-50 px-2 py-0.5 rounded border border-blue-200 uppercase">
              Module 11
            </span>
            <h3 className="text-sm font-bold text-slate-900">Interactive Text Intelligence Prediction</h3>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            Test trained parameter-efficient language model adapters on arbitrary natural language input.
          </p>
        </div>

        {experiments.length > 0 && (
          <div className="flex items-center space-x-2 text-xs">
            <span className="text-slate-500 font-medium">Model Adapter:</span>
            <select
              value={selectedExpId}
              onChange={(e) => setSelectedExpId(e.target.value)}
              className="bg-slate-50 border border-slate-300 rounded-lg px-3 py-1.5 text-xs text-slate-800 font-semibold focus:ring-2 focus:ring-blue-500 focus:outline-none"
            >
              {experiments.map((exp) => (
                <option key={exp.id} value={exp.id}>
                  {exp.name} ({exp.method.toUpperCase()} • {exp.base_model})
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {experiments.length === 0 ? (
        <div className="bg-white rounded-xl border border-slate-200 p-12 text-center shadow-sm">
          <Cpu className="w-10 h-10 text-slate-300 mx-auto mb-2" />
          <h4 className="text-sm font-bold text-slate-800">No Trained Models Available</h4>
          <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
            You must train a parameter-efficient model adapter first in Model Training before running text predictions.
          </p>
          <button
            onClick={() => onNavigate('training')}
            className="mt-4 bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg transition-colors inline-flex items-center space-x-1.5"
          >
            <span>Go to Model Training →</span>
          </button>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Mode Switcher: Single vs Batch */}
          <div className="flex space-x-2 border-b border-slate-200 pb-2">
            <button
              onClick={() => setBatchMode(false)}
              className={`text-xs font-semibold px-3 py-1.5 rounded-lg transition-colors ${
                !batchMode ? 'bg-blue-600 text-white' : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              Single Text Inference
            </button>
            <button
              onClick={() => setBatchMode(true)}
              className={`text-xs font-semibold px-3 py-1.5 rounded-lg transition-colors ${
                batchMode ? 'bg-blue-600 text-white' : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              Batch Text Inference
            </button>
          </div>

          {errorMsg && (
            <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-xs flex items-center space-x-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-600" />
              <span>{errorMsg}</span>
            </div>
          )}

          {!batchMode ? (
            /* Single Text Prediction Form & Result */
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Input Form (7 Cols) */}
              <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
                <form onSubmit={handlePredictSingle} className="space-y-4">
                  <div>
                    <label className="block text-xs font-bold text-slate-800 mb-1">
                      Input Sentence or Paragraph
                    </label>
                    <textarea
                      rows={4}
                      value={inputText}
                      onChange={(e) => setInputText(e.target.value)}
                      placeholder="Type or paste text to classify..."
                      className="w-full bg-slate-50 border border-slate-300 rounded-lg p-3 text-xs text-slate-800 focus:ring-2 focus:ring-blue-500 focus:outline-none"
                    />
                  </div>

                  {/* Quick-Fill Academic Benchmarks */}
                  <div>
                    <span className="text-[11px] font-semibold text-slate-500 block mb-1.5">
                      Sample Prompts (Click to test):
                    </span>
                    <div className="grid grid-cols-2 gap-2">
                      {SAMPLE_TEXTS.map((sample, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setInputText(sample.text)}
                          className="p-2 rounded-lg border border-slate-200 bg-slate-50 hover:bg-blue-50 hover:border-blue-200 text-left transition-colors"
                        >
                          <span className="text-[10px] font-bold text-blue-700 block">{sample.title}</span>
                          <p className="text-[10px] text-slate-500 truncate mt-0.5">{sample.text}</p>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex justify-end pt-2">
                    <button
                      type="submit"
                      disabled={loading || !inputText.trim()}
                      className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-5 py-2.5 rounded-lg flex items-center space-x-1.5 transition-colors shadow-sm disabled:opacity-50"
                    >
                      <Send className="w-3.5 h-3.5" />
                      <span>{loading ? 'Running Adapter Inference...' : 'Classify Text'}</span>
                    </button>
                  </div>
                </form>
              </div>

              {/* Output Result Card (5 Cols) */}
              <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between">
                <div>
                  <h4 className="text-sm font-bold text-slate-900 pb-2 border-b border-slate-100 mb-4">
                    Predicted Classification & Confidence
                  </h4>

                  {result ? (
                    <div className="space-y-4">
                      {/* Top Predicted Badge */}
                      <div className="bg-blue-50 border border-blue-200 rounded-xl p-4 text-center">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-blue-700 block">
                          Predicted Class
                        </span>
                        <div className="text-2xl font-bold text-slate-900 mt-1">{result.predicted_label}</div>
                        <div className="mt-1 inline-flex items-center space-x-1 text-xs font-semibold text-blue-600 font-mono">
                          <span>Confidence:</span>
                          <span>{(result.confidence * 100).toFixed(1)}%</span>
                        </div>
                      </div>

                      {/* Class Softmax Probability Bars */}
                      <div className="space-y-2.5">
                        <span className="text-[11px] font-semibold text-slate-600 block">
                          Softmax Probability Distribution:
                        </span>
                        {result.probabilities.map((prob) => (
                          <div key={prob.label} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className="font-medium text-slate-700">{prob.label}</span>
                              <span className="font-mono text-slate-500 font-semibold">
                                {(prob.score * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="w-full bg-slate-100 rounded-full h-2 overflow-hidden">
                              <div
                                className={`h-2 rounded-full transition-all duration-300 ${
                                  prob.label === result.predicted_label ? 'bg-blue-600' : 'bg-slate-300'
                                }`}
                                style={{ width: `${prob.score * 100}%` }}
                              ></div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div className="py-12 text-center text-slate-400">
                      <MessageSquareText className="w-8 h-8 text-slate-300 mx-auto mb-2" />
                      <p className="text-xs font-medium text-slate-600">No prediction generated yet</p>
                      <p className="text-[11px] text-slate-400 mt-0.5">
                        Enter text or click a sample prompt and press "Classify Text".
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : (
            /* Batch Text Inference */
            <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
              <div>
                <label className="block text-xs font-bold text-slate-800 mb-1">
                  Batch Input (One sentence per line)
                </label>
                <textarea
                  rows={5}
                  value={batchInput}
                  onChange={(e) => setBatchInput(e.target.value)}
                  className="w-full bg-slate-50 border border-slate-300 rounded-lg p-3 text-xs text-slate-800 font-mono focus:ring-2 focus:ring-blue-500 focus:outline-none"
                />
              </div>

              <div className="flex justify-between items-center">
                <span className="text-xs text-slate-500">
                  {batchInput.split('\n').filter((l) => l.trim()).length} lines detected
                </span>
                <button
                  onClick={handlePredictBatch}
                  disabled={batchLoading || !batchInput.trim()}
                  className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg flex items-center space-x-1.5 transition-colors disabled:opacity-50"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>{batchLoading ? 'Processing Batch...' : 'Run Batch Inference'}</span>
                </button>
              </div>

              {batchResults.length > 0 && (
                <div className="pt-4 border-t border-slate-100 space-y-3">
                  <div className="flex items-center justify-between">
                    <h5 className="text-xs font-bold text-slate-900">Batch Inference Results</h5>
                    <button
                      onClick={downloadBatchCSV}
                      className="bg-slate-900 hover:bg-slate-800 text-white text-[11px] font-semibold px-3 py-1.5 rounded-lg flex items-center space-x-1.5 transition-colors"
                    >
                      <Download className="w-3 h-3" />
                      <span>Download Predictions CSV</span>
                    </button>
                  </div>

                  <div className="overflow-x-auto max-h-72">
                    <table className="w-full text-left text-xs border-collapse">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold sticky top-0">
                          <th className="py-2 px-3">#</th>
                          <th className="py-2 px-3">Input Text</th>
                          <th className="py-2 px-3">Predicted Label</th>
                          <th className="py-2 px-3">Confidence</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {batchResults.map((r, idx) => (
                          <tr key={idx} className="hover:bg-slate-50/50">
                            <td className="py-2 px-3 text-slate-400 font-mono">{idx + 1}</td>
                            <td className="py-2 px-3 text-slate-800 max-w-lg truncate">{r.text}</td>
                            <td className="py-2 px-3">
                              <span className="font-semibold bg-blue-50 text-blue-800 px-2 py-0.5 rounded text-[11px]">
                                {r.predicted_label}
                              </span>
                            </td>
                            <td className="py-2 px-3 font-mono font-bold text-slate-700">
                              {(r.confidence * 100).toFixed(1)}%
                            </td>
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
      )}
    </div>
  );
};
