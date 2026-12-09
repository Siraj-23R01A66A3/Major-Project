import React, { useState, useEffect } from 'react';
import {
  CheckCircle2,
  AlertCircle,
  Play,
  Award,
  Layers,
  ArrowRight,
  Download,
  FileText,
  RefreshCw,
  HelpCircle
} from 'lucide-react';
import { ExperimentsAPI, EvaluationAPI, ReportsAPI } from '../services/api';
import { Experiment, TestMetrics } from '../types';

interface ModelEvaluationProps {
  onNavigate: (page: string) => void;
  selectedExpId?: string;
}

export const ModelEvaluation: React.FC<ModelEvaluationProps> = ({ onNavigate, selectedExpId }) => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [activeExpId, setActiveExpId] = useState<string>('');
  const [metrics, setMetrics] = useState<TestMetrics | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [evaluating, setEvaluating] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const loadData = async (targetId?: string) => {
    setLoading(true);
    try {
      const list = await ExperimentsAPI.list();
      setExperiments(list);
      const completed = list.filter((e) => e.status === 'completed');
      if (completed.length > 0) {
        const idToSelect = targetId || selectedExpId || activeExpId || completed[0].id;
        setActiveExpId(idToSelect);
        await loadExperimentMetrics(idToSelect);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const loadExperimentMetrics = async (expId: string) => {
    setActiveExpId(expId);
    setErrorMsg('');
    try {
      const res = await EvaluationAPI.results(expId);
      setMetrics(res);
    } catch (err: any) {
      // Evaluation not yet executed
      setMetrics(null);
    }
  };

  useEffect(() => {
    loadData(selectedExpId);
  }, [selectedExpId]);

  const handleRunEvaluation = async () => {
    if (!activeExpId) return;
    setEvaluating(true);
    setErrorMsg('');
    try {
      const res = await EvaluationAPI.evaluate(activeExpId);
      setMetrics(res);
      await loadData(activeExpId);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Evaluation failed on test partition.');
    } finally {
      setEvaluating(false);
    }
  };

  const activeExp = experiments.find((e) => e.id === activeExpId);

  return (
    <div className="space-y-6">
      {/* Reference Image 2 Phase 3 Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <span className="text-xs font-bold text-emerald-600 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200 uppercase">
              Reference Image 2 Workflow
            </span>
            <h3 className="text-sm font-bold text-slate-900">
              Phase 3: Model Testing & Evaluation (Held-Out Test Subset)
            </h3>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            Evaluate final model predictions against true ground truth labels on completely unseen 15% test data.
          </p>
        </div>

        <div className="flex items-center space-x-3 text-xs">
          <span className="text-slate-500">Trained Experiment:</span>
          <select
            value={activeExpId}
            onChange={(e) => loadExperimentMetrics(e.target.value)}
            className="bg-slate-50 border border-slate-300 rounded-lg px-3 py-1.5 text-xs text-slate-800 font-medium"
          >
            {experiments
              .filter((e) => e.status === 'completed')
              .map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name} ({e.method.toUpperCase()} - {e.base_model})
                </option>
              ))}
          </select>
          <button
            onClick={handleRunEvaluation}
            disabled={evaluating || !activeExpId}
            className="bg-emerald-600 hover:bg-emerald-500 text-white font-semibold px-4 py-2 rounded-lg flex items-center space-x-1.5 transition-colors shadow-sm disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{evaluating ? 'Evaluating on Test...' : 'Run Test Evaluation'}</span>
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-xs flex items-center space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      {metrics ? (
        <div className="space-y-6">
          {/* Key Classification Metrics Cards (Ref: Image 2 Examples) */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Test Accuracy</span>
              <div className="text-2xl font-bold text-slate-900 mt-1 font-mono">
                {(metrics.accuracy * 100).toFixed(2)}%
              </div>
              <span className="text-[10px] text-slate-500 mt-0.5 block">Overall Correct / Total</span>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Macro F1-Score</span>
              <div className="text-2xl font-bold text-emerald-600 mt-1 font-mono">
                {(metrics.macro_f1 * 100).toFixed(2)}%
              </div>
              <span className="text-[10px] text-slate-500 mt-0.5 block">Unweighted Class Mean F1</span>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Macro Precision</span>
              <div className="text-2xl font-bold text-blue-600 mt-1 font-mono">
                {(metrics.macro_precision * 100).toFixed(2)}%
              </div>
              <span className="text-[10px] text-slate-500 mt-0.5 block">Precision Across Classes</span>
            </div>

            <div className="bg-white p-4 rounded-xl border border-slate-200 shadow-sm">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Macro Recall</span>
              <div className="text-2xl font-bold text-purple-600 mt-1 font-mono">
                {(metrics.macro_recall * 100).toFixed(2)}%
              </div>
              <span className="text-[10px] text-slate-500 mt-0.5 block">True Positive Rate</span>
            </div>
          </div>

          {/* Confusion Matrix & Per-Class Breakdown Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Confusion Matrix Heatmap (Ref: Image 2) (6 Cols) */}
            <div className="lg:col-span-6 bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">Confusion Matrix</h4>
                  <p className="text-xs text-slate-500">Predicted classes vs ground truth actual labels</p>
                </div>
                {activeExpId && (
                  <a
                    href={ReportsAPI.downloadConfusionMatrixUrl(activeExpId)}
                    className="text-xs text-blue-600 hover:underline flex items-center space-x-1"
                  >
                    <Download className="w-3 h-3" />
                    <span>Download PNG</span>
                  </a>
                )}
              </div>

              {metrics.confusion_matrix && (
                <div className="overflow-x-auto">
                  <table className="w-full text-center text-xs border-collapse">
                    <thead>
                      <tr>
                        <th className="p-2 text-slate-400 font-semibold text-[11px]">Actual \ Pred</th>
                        {metrics.confusion_matrix.labels.map((lbl) => (
                          <th key={lbl} className="p-2 font-bold text-slate-800 text-[11px]">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {metrics.confusion_matrix.matrix.map((row, rIdx) => (
                        <tr key={rIdx}>
                          <td className="p-2 font-bold text-slate-800 text-[11px] text-right">
                            {metrics.confusion_matrix.labels[rIdx]}
                          </td>
                          {row.map((val, cIdx) => {
                            const isDiagonal = rIdx === cIdx;
                            return (
                              <td
                                key={cIdx}
                                className={`p-3 font-mono font-bold text-xs border border-slate-100 ${
                                  isDiagonal
                                    ? 'bg-blue-100/80 text-blue-900'
                                    : val > 0
                                    ? 'bg-rose-50 text-rose-800'
                                    : 'bg-slate-50 text-slate-400'
                                }`}
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div className="flex items-center justify-between text-[11px] text-slate-400 mt-3 pt-2 border-t border-slate-100">
                    <span>Diagonal = True Positives (Correct)</span>
                    <span className="text-rose-600 font-medium">Off-Diagonal = Misclassifications</span>
                  </div>
                </div>
              )}
            </div>

            {/* Per-Class Metrics Table (6 Cols) */}
            <div className="lg:col-span-6 bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">Per-Class Performance Breakdown</h4>
                  <p className="text-xs text-slate-500">Precision, Recall, and F1 per category</p>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                      <th className="py-2.5 px-3">Class</th>
                      <th className="py-2.5 px-3">Precision</th>
                      <th className="py-2.5 px-3">Recall</th>
                      <th className="py-2.5 px-3">F1-Score</th>
                      <th className="py-2.5 px-3">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(metrics.per_class).map(([cName, sc]) => (
                      <tr key={cName} className="hover:bg-slate-50/50">
                        <td className="py-2.5 px-3 font-bold text-slate-900">{cName}</td>
                        <td className="py-2.5 px-3 font-mono text-slate-700">{(sc.precision * 100).toFixed(1)}%</td>
                        <td className="py-2.5 px-3 font-mono text-slate-700">{(sc.recall * 100).toFixed(1)}%</td>
                        <td className="py-2.5 px-3 font-mono font-bold text-emerald-700">
                          {(sc.f1 * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono text-slate-500">{sc.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Misclassified Examples Qualitative Inspection */}
          {metrics.misclassified_examples && metrics.misclassified_examples.length > 0 && (
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-3 pb-2 border-b border-slate-100">
                <div>
                  <h4 className="text-sm font-bold text-slate-900">Error Analysis: Misclassified Samples</h4>
                  <p className="text-xs text-slate-500">Qualitative error inspection for academic discussion</p>
                </div>
                <span className="text-xs font-semibold text-rose-700 bg-rose-50 px-2 py-0.5 rounded border border-rose-200">
                  {metrics.misclassified_examples.length} Sample Errors
                </span>
              </div>

              <div className="space-y-2.5 max-h-72 overflow-y-auto">
                {metrics.misclassified_examples.map((item, idx) => (
                  <div key={idx} className="p-3 rounded-lg border border-slate-200/80 bg-slate-50/50 text-xs">
                    <p className="text-slate-800 leading-relaxed font-sans">{item.text}</p>
                    <div className="flex items-center space-x-4 mt-2 text-[11px] pt-1 border-t border-slate-200/60">
                      <span className="text-emerald-700 font-semibold">
                        True Label: <strong className="underline">{item.actual_label}</strong>
                      </span>
                      <span className="text-rose-700 font-semibold">
                        Predicted: <strong className="underline">{item.predicted_label}</strong>
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Deploy Model to Live Prediction Banner */}
          <div className="bg-gradient-to-r from-emerald-800 to-teal-900 text-white rounded-xl p-5 shadow-sm flex flex-col sm:flex-row items-center justify-between gap-4">
            <div>
              <h4 className="text-sm font-bold">Model Verified on Held-Out Test Data</h4>
              <p className="text-xs text-emerald-100 mt-0.5">
                Adapter checkpoint validated with { (metrics.accuracy * 100).toFixed(1) }% accuracy. Ready for live text intelligence inference.
              </p>
            </div>
            <button
              onClick={() => onNavigate('predictions')}
              className="bg-white text-emerald-900 hover:bg-emerald-50 text-xs font-bold px-4 py-2 rounded-lg flex items-center space-x-1.5 transition-colors shrink-0 shadow"
            >
              <span>Test Live Predictions (Module 8)</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      ) : (
        <div className="bg-white rounded-xl border border-slate-200 p-12 text-center shadow-sm">
          <Award className="w-10 h-10 text-slate-300 mx-auto mb-2" />
          <h4 className="text-sm font-bold text-slate-800">No Evaluation Performed Yet for this Experiment</h4>
          <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
            Click "Run Test Evaluation" above to compute unbiased test accuracy, macro F1, confusion matrix, and error breakdown.
          </p>
        </div>
      )}
    </div>
  );
};
