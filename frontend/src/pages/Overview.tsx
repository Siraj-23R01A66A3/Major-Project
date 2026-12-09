import React, { useState, useEffect, useRef } from 'react';
import {
  Database,
  Cpu,
  Layers,
  Award,
  ArrowRight,
  TrendingUp,
  AlertTriangle,
  FileCheck2,
  Clock,
  Sparkles,
  Zap,
  Play,
  Upload,
  Send,
  CheckCircle2,
  AlertCircle,
  MessageSquareText,
  RefreshCw
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid
} from 'recharts';
import { WorkflowIndicator } from '../components/workflow/WorkflowIndicator';
import { DatasetsAPI, ExperimentsAPI, TrainingAPI, EvaluationAPI, PredictionsAPI } from '../services/api';
import { DatasetSummary, Experiment, TestMetrics, PredictionResult } from '../types';

interface OverviewProps {
  onNavigate: (page: string) => void;
}

export const Overview: React.FC<OverviewProps> = ({ onNavigate }) => {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeDataset, setActiveDataset] = useState<DatasetSummary | null>(null);

  // Auto-Run Pipeline State
  const [autoDsId, setAutoDsId] = useState<string>('');
  const [autoMethod, setAutoMethod] = useState<'lora' | 'head_tuning' | 'full_finetune'>('lora');
  const [autoModel, setAutoModel] = useState<string>('distilbert-base-uncased');
  const [autoSampleSize, setAutoSampleSize] = useState<string>('50');
  const [autoStatus, setAutoStatus] = useState<string>('idle'); // idle, cleaning, splitting, training, evaluating, ready, error
  const [autoError, setAutoError] = useState<string>('');
  const [autoStepMsg, setAutoStepMsg] = useState<string>('');
  const [autoJobStatus, setAutoJobStatus] = useState<any>(null);
  const [autoMetrics, setAutoMetrics] = useState<TestMetrics | null>(null);
  const [autoExpId, setAutoExpId] = useState<string>('');

  // Quick Prediction State
  const [quickInput, setQuickInput] = useState<string>('NASA rover discovers organic molecules and water ice beneath lunar surface.');
  const [quickPred, setQuickPred] = useState<PredictionResult | null>(null);
  const [predLoading, setPredLoading] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);

  const loadOverviewData = async () => {
    try {
      const [dsList, expList] = await Promise.all([DatasetsAPI.list(), ExperimentsAPI.list()]);
      setDatasets(dsList);
      setExperiments(expList);
      if (dsList.length > 0) {
        setAutoDsId(dsList[0].id);
        try {
          const detailed = await DatasetsAPI.get(dsList[0].id);
          setActiveDataset(detailed);
        } catch {
          setActiveDataset(dsList[0]);
        }
      }
      setLoading(false);
    } catch (err) {
      console.error('Failed to load overview data:', err);
      setLoading(false);
    }
  };

  useEffect(() => {
    loadOverviewData();
  }, []);

  const latestExp = experiments.length > 0 ? experiments[0] : null;
  const completedExps = experiments.filter((e) => e.status === 'completed');

  // Compute pipeline progress index (0 to 7)
  let currentStepIndex = 0;
  if (datasets.length > 0) currentStepIndex = 1;
  if (activeDataset?.is_cleaned) currentStepIndex = 2;
  if (completedExps.length > 0) currentStepIndex = 7;
  else if (experiments.some((e) => e.status === 'training')) currentStepIndex = 5;
  else if (experiments.length > 0) currentStepIndex = 4;

  const classData = activeDataset?.label_distribution
    ? Object.entries(activeDataset.label_distribution).map(([name, count]) => ({
        name,
        count,
      }))
    : [];

  // Quick file upload handler
  const handleQuickUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const file = e.target.files[0];
    setUploading(true);
    setAutoError('');
    try {
      const res = await DatasetsAPI.upload(file);
      await loadOverviewData();
      setAutoStepMsg(`Uploaded ${file.name} successfully!`);
    } catch (err: any) {
      setAutoError(err.response?.data?.detail || 'Upload failed');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  // 1-Click Auto Run Pipeline
  const handleRunAutoPipeline = async () => {
    if (!autoDsId) return;
    setAutoStatus('cleaning');
    setAutoError('');
    setAutoStepMsg('Step 1/4: Cleaning data and encoding categorical targets...');
    setAutoMetrics(null);
    setQuickPred(null);

    try {
      // 1. Clean dataset
      const curDs = datasets.find((d) => d.id === autoDsId) || datasets[0];
      const textCol = curDs.text_column || (curDs.columns.length > 1 ? curDs.columns[1] : curDs.columns[0]);
      const targetCol = curDs.target_column || curDs.columns[0];

      const cleanRes = await DatasetsAPI.clean(autoDsId, {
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
        text_column: textCol,
        target_column: targetCol,
      });

      // 2. Create Stratified Split
      setAutoStatus('splitting');
      setAutoStepMsg('Step 2/4: Creating reproducible stratified 70/15/15 train/val/test split...');
      const sampleLimit = autoSampleSize === 'all' ? null : parseInt(autoSampleSize, 10);
      const splitRes = await DatasetsAPI.split(cleanRes.cleaned_dataset_id, {
        train_ratio: 0.70,
        val_ratio: 0.15,
        test_ratio: 0.15,
        random_seed: 42,
        stratified: true,
        small_data_subset_size: sampleLimit,
      });

      // 3. Create Experiment
      setAutoStatus('training');
      setAutoStepMsg(`Step 3/4: Training foundation model (${autoModel}) using ${autoMethod.toUpperCase()}...`);
      const expName = `Auto-${autoMethod.toUpperCase()}-${autoModel.split('-')[0]}-${autoSampleSize}`;
      const expRes = await ExperimentsAPI.create({
        name: expName,
        base_model: autoModel,
        method: autoMethod,
        dataset_id: cleanRes.cleaned_dataset_id,
        split_id: splitRes.id,
        train_sample_size: sampleLimit,
        hyperparameters: {
          lora_r: 8,
          lora_alpha: 16,
          lora_dropout: 0.05,
          learning_rate: autoMethod === 'head_tuning' ? 1e-3 : autoMethod === 'full_finetune' ? 2e-5 : 2e-4,
          epochs: 2,
          batch_size: 8,
          weight_decay: 0.01,
          warmup_ratio: 0.1,
          max_length: 128,
          seed: 42,
          fp16: false,
        },
      });
      setAutoExpId(expRes.id);

      // Start Training Job
      const job = await TrainingAPI.start(expRes.id);

      // Poll until training finishes
      const pollInterval = setInterval(async () => {
        try {
          const status = await TrainingAPI.status(job.id);
          setAutoJobStatus(status);
          if (status.status === 'completed') {
            clearInterval(pollInterval);
            // 4. Run Evaluation on Held-Out Test Set
            setAutoStatus('evaluating');
            setAutoStepMsg('Step 4/4: Evaluating final adapter on held-out test data...');
            const testEval = await EvaluationAPI.evaluate(expRes.id);
            setAutoMetrics(testEval);
            setAutoStatus('ready');
            setAutoStepMsg('Pipeline completed! Model is ready for text predictions below.');
            await loadOverviewData();
          } else if (status.status === 'failed' || status.status === 'cancelled') {
            clearInterval(pollInterval);
            setAutoStatus('error');
            setAutoError(status.error_message || 'Training failed');
          }
        } catch (pollErr) {
          console.error(pollErr);
        }
      }, 2000);
    } catch (err: any) {
      setAutoStatus('error');
      setAutoError(err.response?.data?.detail || err.message || 'Auto-run pipeline failed');
    }
  };

  // Quick single prediction
  const handleQuickPredict = async () => {
    const targetId = autoExpId || latestExp?.id;
    if (!targetId || !quickInput.trim()) return;
    setPredLoading(true);
    try {
      const res = await PredictionsAPI.predictSingle(targetId, quickInput.trim());
      setQuickPred(res);
    } catch (err: any) {
      setAutoError('Inference failed: ' + (err.response?.data?.detail || err.message));
    } finally {
      setPredLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Visual Workflow Indicator */}
      <WorkflowIndicator currentStepIndex={currentStepIndex} onStepClick={(idx) => {}} />

      {/* Hero Welcome Banner */}
      <div className="bg-gradient-to-r from-blue-900 via-slate-900 to-indigo-950 text-white rounded-2xl p-6 shadow-md border border-slate-800 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div className="space-y-1 max-w-2xl">
          <div className="inline-flex items-center space-x-1.5 bg-blue-500/20 text-blue-300 text-xs px-2.5 py-0.5 rounded-full border border-blue-400/30 font-medium">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Academic Research Project</span>
          </div>
          <h2 className="text-xl font-bold tracking-tight">
            Parameter-Efficient Transfer Learning for Text Intelligence
          </h2>
          <p className="text-xs text-slate-300 leading-relaxed">
            Adapting foundation language models with minimal data using Low-Rank Adaptation (LoRA),
            Classification Head tuning, and full fine-tuning baselines under constrained regimes.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <label className="cursor-pointer bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold px-4 py-2 rounded-lg transition-colors flex items-center space-x-1.5 shadow">
            <Upload className="w-3.5 h-3.5" />
            <span>{uploading ? 'Uploading...' : 'Upload Any CSV'}</span>
            <input type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={handleQuickUpload} disabled={uploading} />
          </label>
          <button
            onClick={() => onNavigate('training')}
            className="bg-purple-600 hover:bg-purple-500 text-white text-xs font-semibold px-4 py-2 rounded-lg transition-colors flex items-center space-x-1.5 shadow"
          >
            <span>Full Training Studio</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* 1-CLICK AUTO RUN DASHBOARD PIPELINE */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div className="flex items-center space-x-2">
            <div className="w-7 h-7 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center font-bold">
              <Zap className="w-4 h-4 fill-current" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900">1-Click Automated Pipeline</h3>
              <p className="text-xs text-slate-500">
                Upload or select any CSV: cleans data, splits partitions, trains selected algorithm, and outputs live predictions.
              </p>
            </div>
          </div>
          {autoStatus === 'idle' && (
            <button
              onClick={handleRunAutoPipeline}
              className="bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white text-xs font-bold px-5 py-2.5 rounded-lg flex items-center space-x-2 shadow transition-all"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Auto-Run Pipeline</span>
            </button>
          )}
        </div>

        {/* Configuration Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div>
            <label className="block text-[11px] font-semibold text-slate-700 mb-1">Dataset</label>
            <select
              value={autoDsId}
              onChange={(e) => setAutoDsId(e.target.value)}
              disabled={autoStatus !== 'idle' && autoStatus !== 'ready' && autoStatus !== 'error'}
              className="w-full bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs text-slate-800"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.row_count.toLocaleString()} rows)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-semibold text-slate-700 mb-1">Algorithm Strategy</label>
            <select
              value={autoMethod}
              onChange={(e) => setAutoMethod(e.target.value as any)}
              disabled={autoStatus !== 'idle' && autoStatus !== 'ready' && autoStatus !== 'error'}
              className="w-full bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-purple-700"
            >
              <option value="lora">LoRA (PEFT Adapter) — Recommended</option>
              <option value="head_tuning">Head Tuning (Frozen Base)</option>
              <option value="full_finetune">Full Fine-Tuning</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-semibold text-slate-700 mb-1">Few-Shot Sample Size</label>
            <select
              value={autoSampleSize}
              onChange={(e) => setAutoSampleSize(e.target.value)}
              disabled={autoStatus !== 'idle' && autoStatus !== 'ready' && autoStatus !== 'error'}
              className="w-full bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 font-medium"
            >
              <option value="50">50 Examples (Ultra Fast)</option>
              <option value="100">100 Examples</option>
              <option value="250">250 Examples (Academic Standard)</option>
              <option value="500">500 Examples</option>
              <option value="all">Full Train Set (~70%)</option>
            </select>
          </div>

          <div>
            <label className="block text-[11px] font-semibold text-slate-700 mb-1">Foundation Model</label>
            <select
              value={autoModel}
              onChange={(e) => setAutoModel(e.target.value)}
              disabled={autoStatus !== 'idle' && autoStatus !== 'ready' && autoStatus !== 'error'}
              className="w-full bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs text-slate-800"
            >
              <option value="distilbert-base-uncased">DistilBERT (Fastest, 66M)</option>
              <option value="bert-base-uncased">BERT Base (110M)</option>
              <option value="roberta-base">RoBERTa Base (125M)</option>
            </select>
          </div>
        </div>

        {/* Live Status & Progress Banner */}
        {autoStatus !== 'idle' && (
          <div className="p-3.5 rounded-lg border bg-slate-50 border-slate-200 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-800 flex items-center space-x-2">
                {autoStatus === 'ready' ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                ) : autoStatus === 'error' ? (
                  <AlertCircle className="w-4 h-4 text-rose-600" />
                ) : (
                  <RefreshCw className="w-4 h-4 text-blue-600 animate-spin" />
                )}
                <span>{autoStepMsg}</span>
              </span>
              <span className="font-mono text-[10px] font-bold uppercase px-2 py-0.5 rounded bg-slate-200 text-slate-700">
                {autoStatus.toUpperCase()}
              </span>
            </div>

            {autoJobStatus && autoStatus === 'training' && (
              <div className="space-y-1 pt-1">
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>Epoch {autoJobStatus.current_epoch} / {autoJobStatus.total_epochs}</span>
                  <span>Progress: {autoJobStatus.progress_percent}%</span>
                </div>
                <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-purple-600 h-2 rounded-full transition-all duration-300"
                    style={{ width: `${autoJobStatus.progress_percent}%` }}
                  ></div>
                </div>
              </div>
            )}

            {autoMetrics && autoStatus === 'ready' && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-slate-200">
                <div className="bg-white p-2 rounded border border-slate-200">
                  <span className="text-[10px] text-slate-400 block uppercase">Test Accuracy</span>
                  <span className="font-bold text-slate-800 text-sm font-mono">{(autoMetrics.accuracy * 100).toFixed(2)}%</span>
                </div>
                <div className="bg-white p-2 rounded border border-slate-200">
                  <span className="text-[10px] text-slate-400 block uppercase">Macro F1</span>
                  <span className="font-bold text-emerald-600 text-sm font-mono">{(autoMetrics.macro_f1 * 100).toFixed(2)}%</span>
                </div>
                <div className="bg-white p-2 rounded border border-slate-200">
                  <span className="text-[10px] text-slate-400 block uppercase">Precision</span>
                  <span className="font-bold text-blue-600 text-sm font-mono">{(autoMetrics.macro_precision * 100).toFixed(2)}%</span>
                </div>
                <div className="bg-white p-2 rounded border border-slate-200">
                  <span className="text-[10px] text-slate-400 block uppercase">Recall</span>
                  <span className="font-bold text-purple-600 text-sm font-mono">{(autoMetrics.macro_recall * 100).toFixed(2)}%</span>
                </div>
              </div>
            )}

            {autoError && (
              <div className="text-rose-700 bg-rose-50 border border-rose-200 p-2 rounded text-xs">
                {autoError}
              </div>
            )}
          </div>
        )}

        {/* Live Prediction Box directly in Dashboard */}
        {(autoStatus === 'ready' || completedExps.length > 0) && (
          <div className="p-4 rounded-xl border border-blue-200 bg-blue-50/40 space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-bold text-blue-900 flex items-center space-x-1.5">
                <MessageSquareText className="w-4 h-4 text-blue-600" />
                <span>Test Live Prediction on Adapted Model</span>
              </h4>
              <span className="text-[10px] bg-blue-100 text-blue-800 px-2 py-0.5 rounded font-mono">
                {autoExpId || latestExp?.name}
              </span>
            </div>

            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="text"
                value={quickInput}
                onChange={(e) => setQuickInput(e.target.value)}
                placeholder="Enter sample sentence to classify..."
                className="flex-1 bg-white border border-slate-300 rounded-lg px-3 py-2 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
              <button
                onClick={handleQuickPredict}
                disabled={predLoading || !quickInput.trim()}
                className="bg-blue-600 hover:bg-blue-500 text-white text-xs font-bold px-4 py-2 rounded-lg flex items-center space-x-1.5 shadow transition-colors disabled:opacity-50"
              >
                <Send className="w-3.5 h-3.5" />
                <span>{predLoading ? 'Predicting...' : 'Predict'}</span>
              </button>
            </div>

            {quickPred && (
              <div className="bg-white p-3 rounded-lg border border-slate-200 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <span className="text-slate-500 text-[11px]">Predicted Class:</span>
                  <div className="text-base font-bold text-slate-900">{quickPred.predicted_label}</div>
                </div>
                <div className="font-mono text-blue-700 font-bold text-xs bg-blue-50 px-2.5 py-1 rounded border border-blue-200">
                  Confidence: {(quickPred.confidence * 100).toFixed(1)}%
                </div>
                <div className="flex flex-wrap gap-2 text-[10px]">
                  {quickPred.probabilities.map((p) => (
                    <span key={p.label} className="bg-slate-100 px-2 py-0.5 rounded text-slate-700">
                      {p.label}: {(p.score * 100).toFixed(0)}%
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Summary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase text-slate-400 tracking-wider">Total Records</span>
            <div className="w-7 h-7 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
              <Database className="w-4 h-4" />
            </div>
          </div>
          <div className="text-2xl font-bold text-slate-900">
            {activeDataset ? activeDataset.row_count.toLocaleString() : '—'}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            {activeDataset ? activeDataset.name : 'No dataset selected yet'}
          </p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase text-slate-400 tracking-wider">Target Classes</span>
            <div className="w-7 h-7 rounded-lg bg-emerald-50 text-emerald-600 flex items-center justify-center">
              <Layers className="w-4 h-4" />
            </div>
          </div>
          <div className="text-2xl font-bold text-slate-900">
            {activeDataset ? Object.keys(activeDataset.label_distribution || {}).length || 4 : '—'}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            {activeDataset ? `Task: ${activeDataset.task_type}` : 'Dataset pending'}
          </p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase text-slate-400 tracking-wider">Latest Test F1</span>
            <div className="w-7 h-7 rounded-lg bg-purple-50 text-purple-600 flex items-center justify-center">
              <Award className="w-4 h-4" />
            </div>
          </div>
          <div className="text-2xl font-bold text-slate-900">
            {latestExp?.test_macro_f1 ? `${(latestExp.test_macro_f1 * 100).toFixed(2)}%` : '—'}
          </div>
          <p className="text-[11px] text-slate-500 mt-1">
            {latestExp ? `${latestExp.method.toUpperCase()} (${latestExp.base_model})` : 'Run an evaluation'}
          </p>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold uppercase text-slate-400 tracking-wider">Completed Exps</span>
            <div className="w-7 h-7 rounded-lg bg-amber-50 text-amber-600 flex items-center justify-center">
              <Clock className="w-4 h-4" />
            </div>
          </div>
          <div className="text-2xl font-bold text-slate-900">{completedExps.length}</div>
          <p className="text-[11px] text-slate-500 mt-1">
            {experiments.length} total experiments logged
          </p>
        </div>
      </div>

      {/* Main Content Grid: Dataset Distribution & Recent Experiments */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Class Distribution Chart */}
        <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
          <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Dataset Class Distribution</h3>
              <p className="text-xs text-slate-500">Number of text instances per classification category</p>
            </div>
            {activeDataset && (
              <span className="text-xs font-medium text-slate-600 bg-slate-100 px-2.5 py-1 rounded-md">
                {activeDataset.filename}
              </span>
            )}
          </div>

          {classData.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={classData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#1e293b',
                      borderRadius: '8px',
                      color: '#fff',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex flex-col items-center justify-center text-center p-6 border-2 border-dashed border-slate-200 rounded-lg">
              <Database className="w-8 h-8 text-slate-300 mb-2" />
              <p className="text-sm font-medium text-slate-600">No dataset distribution available yet</p>
              <p className="text-xs text-slate-400 mt-1 max-w-sm">
                Upload or select a dataset in Dataset Management to compute distribution metrics.
              </p>
            </div>
          )}
        </div>

        {/* Recent Experiments & Activity */}
        <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm flex flex-col">
          <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Recent Experiments</h3>
              <p className="text-xs text-slate-500">Latest PEFT runs and status</p>
            </div>
            <button
              onClick={() => onNavigate('experiments')}
              className="text-xs font-medium text-blue-600 hover:underline"
            >
              View all
            </button>
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto max-h-64">
            {experiments.length > 0 ? (
              experiments.slice(0, 4).map((exp) => (
                <div
                  key={exp.id}
                  className="p-3 rounded-lg border border-slate-100 bg-slate-50/60 hover:bg-slate-100/60 transition-colors"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-slate-800 truncate max-w-[140px]">
                      {exp.name}
                    </span>
                    <span
                      className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                        exp.status === 'completed'
                          ? 'bg-emerald-100 text-emerald-800'
                          : exp.status === 'training'
                          ? 'bg-blue-100 text-blue-800 animate-pulse'
                          : exp.status === 'failed'
                          ? 'bg-rose-100 text-rose-800'
                          : 'bg-slate-200 text-slate-700'
                      }`}
                    >
                      {exp.status.toUpperCase()}
                    </span>
                  </div>
                  <div className="flex items-center justify-between mt-2 text-[11px] text-slate-500 font-mono">
                    <span>{exp.method.toUpperCase()}</span>
                    <span>
                      {exp.test_macro_f1
                        ? `F1: ${(exp.test_macro_f1 * 100).toFixed(1)}%`
                        : exp.trainable_percentage
                        ? `${exp.trainable_percentage}% params`
                        : exp.base_model}
                    </span>
                  </div>
                </div>
              ))
            ) : (
              <div className="h-full flex flex-col items-center justify-center text-center p-4">
                <Cpu className="w-8 h-8 text-slate-300 mb-2" />
                <p className="text-xs font-medium text-slate-600">No experiments executed yet</p>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  Launch a LoRA adaptation run to see metrics.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
