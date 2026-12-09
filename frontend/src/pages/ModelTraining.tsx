import React, { useState, useEffect, useRef } from 'react';
import {
  Cpu,
  Layers,
  Play,
  Square,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Sliders,
  Sparkles,
  ArrowRight,
  Terminal,
  Clock,
  Zap,
  Split
} from 'lucide-react';
import { DatasetsAPI, ModelsAPI, ExperimentsAPI, TrainingAPI } from '../services/api';
import {
  DatasetSummary,
  SplitResult,
  FoundationModelInfo,
  HardwareInfo,
  TrainingJobStatus,
  Experiment
} from '../types';

interface ModelTrainingProps {
  onNavigate: (page: string) => void;
}

export const ModelTraining: React.FC<ModelTrainingProps> = ({ onNavigate }) => {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [splits, setSplits] = useState<SplitResult[]>([]);
  const [selectedSplitId, setSelectedSplitId] = useState<string>('');
  const [models, setModels] = useState<FoundationModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('distilbert-base-uncased');
  const [method, setMethod] = useState<'lora' | 'head_tuning' | 'full_finetune'>('lora');
  const [experimentName, setExperimentName] = useState<string>('DistilBERT-LoRA-AGNews');
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);

  // Split Configuration (Reference Image 2: 70% Train, 15% Val, 15% Test)
  const [trainRatio, setTrainRatio] = useState<number>(0.70);
  const [valRatio, setValRatio] = useState<number>(0.15);
  const [testRatio, setTestRatio] = useState<number>(0.15);
  const [sampleSize, setSampleSize] = useState<string>('250'); // '50', '100', '250', '500', 'all'
  const [splitting, setSplitting] = useState<boolean>(false);

  // Hyperparameters
  const [lr, setLr] = useState<number>(2e-4);
  const [epochs, setEpochs] = useState<number>(3);
  const [batchSize, setBatchSize] = useState<number>(8);
  const [loraR, setLoraR] = useState<number>(8);
  const [loraAlpha, setLoraAlpha] = useState<number>(16);
  const [loraDropout, setLoraDropout] = useState<number>(0.05);

  // Active Job State
  const [activeJobId, setActiveJobId] = useState<string>('');
  const [activeExperimentId, setActiveExperimentId] = useState<string>('');
  const [jobStatus, setJobStatus] = useState<TrainingJobStatus | null>(null);
  const [logs, setLogs] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [isTraining, setIsTraining] = useState<boolean>(false);

  const logsEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Initial fetch
    Promise.all([
      DatasetsAPI.list(),
      ModelsAPI.list(),
      ModelsAPI.hardware(),
    ]).then(([dsList, modelList, hw]) => {
      setDatasets(dsList);
      setModels(modelList);
      setHardware(hw);
      if (dsList.length > 0) {
        setSelectedDatasetId(dsList[0].id);
        loadSplits(dsList[0].id);
      }
    }).catch(err => setErrorMsg("Failed to initialize models or datasets."));
  }, []);

  const loadSplits = async (dsId: string) => {
    try {
      const splitList = await DatasetsAPI.listSplits(dsId);
      setSplits(splitList);
      if (splitList.length > 0) {
        setSelectedSplitId(splitList[0].id);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleDatasetChange = (id: string) => {
    setSelectedDatasetId(id);
    loadSplits(id);
  };

  // Auto-adjust default learning rate when method changes
  useEffect(() => {
    if (method === 'head_tuning') {
      setLr(1e-3);
      setExperimentName(`HeadTuning-${selectedModel.split('-')[0]}-${sampleSize}`);
    } else if (method === 'lora') {
      setLr(2e-4);
      setExperimentName(`LoRA-${selectedModel.split('-')[0]}-${sampleSize}`);
    } else if (method === 'full_finetune') {
      setLr(2e-5);
      setExperimentName(`FullFT-${selectedModel.split('-')[0]}-${sampleSize}`);
    }
  }, [method, selectedModel, sampleSize]);

  // Execute Split
  const handleCreateSplit = async () => {
    if (!selectedDatasetId) return;
    setSplitting(true);
    setErrorMsg('');
    try {
      const subSize = sampleSize === 'all' ? null : parseInt(sampleSize, 10);
      const res = await DatasetsAPI.split(selectedDatasetId, {
        train_ratio: trainRatio,
        val_ratio: valRatio,
        test_ratio: testRatio,
        random_seed: 42,
        stratified: true,
        small_data_subset_size: subSize,
      });
      await loadSplits(selectedDatasetId);
      setSelectedSplitId(res.id);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to split dataset.');
    } finally {
      setSplitting(false);
    }
  };

  // Launch Training
  const handleStartTraining = async () => {
    if (!selectedSplitId || !selectedDatasetId) {
      setErrorMsg('Please select or generate a reproducible data split first.');
      return;
    }
    setErrorMsg('');
    setIsTraining(true);
    setLogs('Initializing experiment and background worker...\n');

    try {
      const subSize = sampleSize === 'all' ? null : parseInt(sampleSize, 10);
      const exp = await ExperimentsAPI.create({
        name: experimentName,
        base_model: selectedModel,
        method: method,
        dataset_id: selectedDatasetId,
        split_id: selectedSplitId,
        train_sample_size: subSize,
        hyperparameters: {
          lora_r: loraR,
          lora_alpha: loraAlpha,
          lora_dropout: loraDropout,
          learning_rate: lr,
          epochs: epochs,
          batch_size: batchSize,
          weight_decay: 0.01,
          warmup_ratio: 0.1,
          max_length: 128,
          seed: 42,
          fp16: hardware?.cuda_available || false,
        },
      });

      setActiveExperimentId(exp.id);
      const job = await TrainingAPI.start(exp.id);
      setActiveJobId(job.id);
      setJobStatus(job);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to launch training.');
      setIsTraining(false);
    }
  };

  // Poll status when active
  useEffect(() => {
    if (!activeJobId || !isTraining) return;

    const interval = setInterval(async () => {
      try {
        const [status, logsData] = await Promise.all([
          TrainingAPI.status(activeJobId),
          TrainingAPI.logs(activeJobId)
        ]);
        setJobStatus(status);
        setLogs(logsData.logs);

        if (status.status === 'completed' || status.status === 'failed' || status.status === 'cancelled') {
          setIsTraining(false);
          clearInterval(interval);
        }
      } catch (err) {
        console.error('Polling error:', err);
      }
    }, 1500);

    return () => clearInterval(interval);
  }, [activeJobId, isTraining]);

  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  const handleCancelJob = async () => {
    if (!activeJobId) return;
    try {
      await TrainingAPI.cancel(activeJobId);
      setIsTraining(false);
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <div className="space-y-6">
      {/* Reference Image 2 ML Pipeline Banner */}
      <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
        <div className="flex items-center space-x-2 mb-1">
          <span className="text-xs font-bold text-purple-600 bg-purple-50 px-2 py-0.5 rounded border border-purple-200 uppercase">
            Reference Image 2 ML Pipeline
          </span>
          <h3 className="text-sm font-bold text-slate-900">
            Phase 1: Data Splitting &nbsp;→&nbsp; Phase 2: Foundation Model Training & Tuning
          </h3>
        </div>
        <p className="text-xs text-slate-500">
          Strict separation of training, validation (for tuning), and held-out test partitions to ensure unbiased evaluation.
        </p>
      </div>

      {errorMsg && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-xs flex items-center space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Main Grid: Left Controls, Right Real-Time Terminal & Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Split & Training Configuration (7 Cols) */}
        <div className="lg:col-span-7 space-y-6">
          {/* Phase 1: Data Splitting Card */}
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center space-x-2">
                <div className="w-6 h-6 rounded-md bg-blue-100 text-blue-700 font-bold text-xs flex items-center justify-center">
                  1
                </div>
                <h4 className="text-sm font-bold text-slate-900">Phase 1: Stratified Data Splitting</h4>
              </div>
              <button
                onClick={handleCreateSplit}
                disabled={splitting || !selectedDatasetId}
                className="bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center space-x-1.5 transition-colors disabled:opacity-50"
              >
                <Split className="w-3.5 h-3.5" />
                <span>{splitting ? 'Splitting...' : 'Generate Split'}</span>
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Target Dataset</label>
                <select
                  value={selectedDatasetId}
                  onChange={(e) => handleDatasetChange(e.target.value)}
                  className="w-full bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs text-slate-800"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} {d.is_cleaned ? '(Cleaned)' : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Minimal-Data Subsampling (Few-Shot PETL)
                </label>
                <select
                  value={sampleSize}
                  onChange={(e) => setSampleSize(e.target.value)}
                  className="w-full bg-slate-50 border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs text-slate-800 font-medium"
                >
                  <option value="50">50 Examples (Ultra Low-Data Regime)</option>
                  <option value="100">100 Examples (Low-Data Regime)</option>
                  <option value="250">250 Examples (Standard Academic Few-Shot)</option>
                  <option value="500">500 Examples (Mid-Data Regime)</option>
                  <option value="1000">1,000 Examples (Extended Few-Shot)</option>
                  <option value="all">Full Training Partition (~70%)</option>
                </select>
              </div>
            </div>

            {/* Split Proportions Badge */}
            <div className="flex items-center space-x-2 text-[11px] bg-slate-50 p-2.5 rounded-lg border border-slate-200">
              <span className="font-semibold text-slate-700">Proportions:</span>
              <span className="text-blue-700 font-bold">70% Training</span>
              <span className="text-slate-400">•</span>
              <span className="text-emerald-700 font-bold">15% Validation</span>
              <span className="text-slate-400">•</span>
              <span className="text-purple-700 font-bold">15% Test (Held-Out)</span>
            </div>

            {splits.length > 0 && (
              <div className="text-[11px] text-slate-600 flex items-center justify-between pt-1">
                <span>Active Split: <strong className="text-slate-800">{splits[0].train_count} train / {splits[0].val_count} val / {splits[0].test_count} test</strong></span>
                <span className="text-emerald-600 font-medium">✓ Stratified (Seed 42)</span>
              </div>
            )}
          </div>

          {/* Phase 2: Model Configuration & Adaptation Method */}
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
            <div className="flex items-center space-x-2 pb-3 border-b border-slate-100">
              <div className="w-6 h-6 rounded-md bg-purple-100 text-purple-700 font-bold text-xs flex items-center justify-center">
                2
              </div>
              <h4 className="text-sm font-bold text-slate-900">Phase 2: Foundation Model & Fine-Tuning Strategy</h4>
            </div>

            {/* Experiment Name */}
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Experiment Name</label>
              <input
                type="text"
                value={experimentName}
                onChange={(e) => setExperimentName(e.target.value)}
                className="w-full bg-slate-50 border border-slate-300 rounded-lg px-3 py-1.5 text-xs text-slate-800 font-medium focus:ring-2 focus:ring-purple-500 focus:outline-none"
              />
            </div>

            {/* Foundation Model Selection */}
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Foundation Model Architecture</label>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {models.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setSelectedModel(m.id)}
                    className={`p-3 rounded-lg border text-left transition-all text-xs ${
                      selectedModel === m.id
                        ? 'border-purple-600 bg-purple-50/60 ring-2 ring-purple-500/20'
                        : 'border-slate-200 hover:border-slate-300 bg-white'
                    }`}
                  >
                    <span className="font-bold text-slate-900 block truncate">{m.name}</span>
                    <span className="text-[10px] text-slate-500 block mt-0.5 font-mono">
                      {(m.total_params / 1e6).toFixed(1)}M parameters
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Three Research Approaches Selection */}
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Parameter-Efficient Adaptation Method</label>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                {/* Method A: Head Tuning */}
                <button
                  type="button"
                  onClick={() => setMethod('head_tuning')}
                  className={`p-3 rounded-lg border text-left transition-all text-xs ${
                    method === 'head_tuning'
                      ? 'border-blue-600 bg-blue-50/60 ring-2 ring-blue-500/20'
                      : 'border-slate-200 hover:border-slate-300 bg-white'
                  }`}
                >
                  <span className="font-bold text-slate-900 block">Approach A: Head Tuning</span>
                  <p className="text-[10px] text-slate-500 mt-1 leading-snug">
                    Freeze base transformer; train only classifier head (~0.05% params). Fast baseline.
                  </p>
                </button>

                {/* Method B: LoRA (PEFT) */}
                <button
                  type="button"
                  onClick={() => setMethod('lora')}
                  className={`p-3 rounded-lg border text-left transition-all text-xs ${
                    method === 'lora'
                      ? 'border-purple-600 bg-purple-50/60 ring-2 ring-purple-500/20'
                      : 'border-slate-200 hover:border-slate-300 bg-white'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-slate-900">Approach B: LoRA</span>
                    <span className="bg-purple-100 text-purple-800 text-[9px] font-bold px-1.5 py-0.2 rounded">PEFT</span>
                  </div>
                  <p className="text-[10px] text-slate-500 mt-1 leading-snug">
                    Freeze base weights; insert low-rank adapter matrices (~1% params).
                  </p>
                </button>

                {/* Method C: Full Fine-Tuning */}
                <button
                  type="button"
                  onClick={() => setMethod('full_finetune')}
                  className={`p-3 rounded-lg border text-left transition-all text-xs ${
                    method === 'full_finetune'
                      ? 'border-indigo-600 bg-indigo-50/60 ring-2 ring-indigo-500/20'
                      : 'border-slate-200 hover:border-slate-300 bg-white'
                  }`}
                >
                  <span className="font-bold text-slate-900 block">Approach C: Full Fine-Tune</span>
                  <p className="text-[10px] text-slate-500 mt-1 leading-snug">
                    Unfreeze all weights (100% params). High memory and prone to overfitting on small data.
                  </p>
                </button>
              </div>
            </div>

            {/* Hyperparameters Config */}
            <div className="pt-2 border-t border-slate-100">
              <h5 className="text-xs font-bold text-slate-800 mb-3 flex items-center space-x-1.5">
                <Sliders className="w-3.5 h-3.5 text-purple-600" />
                <span>Hyperparameter Configuration</span>
              </h5>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div>
                  <label className="block text-[11px] text-slate-500 mb-1">Learning Rate</label>
                  <input
                    type="number"
                    step="0.00001"
                    value={lr}
                    onChange={(e) => setLr(Number(e.target.value))}
                    className="w-full bg-slate-50 border border-slate-300 rounded px-2.5 py-1 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-500 mb-1">Epochs</label>
                  <input
                    type="number"
                    min="1"
                    max="20"
                    value={epochs}
                    onChange={(e) => setEpochs(Number(e.target.value))}
                    className="w-full bg-slate-50 border border-slate-300 rounded px-2.5 py-1 text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-500 mb-1">Batch Size</label>
                  <input
                    type="number"
                    min="1"
                    max="32"
                    value={batchSize}
                    onChange={(e) => setBatchSize(Number(e.target.value))}
                    className="w-full bg-slate-50 border border-slate-300 rounded px-2.5 py-1 text-xs font-mono"
                  />
                </div>
                {method === 'lora' ? (
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">LoRA Rank (r)</label>
                    <input
                      type="number"
                      min="1"
                      max="64"
                      value={loraR}
                      onChange={(e) => setLoraR(Number(e.target.value))}
                      className="w-full bg-slate-50 border border-slate-300 rounded px-2.5 py-1 text-xs font-mono"
                    />
                  </div>
                ) : (
                  <div>
                    <label className="block text-[11px] text-slate-500 mb-1">Weight Decay</label>
                    <input
                      type="number"
                      value={0.01}
                      disabled
                      className="w-full bg-slate-100 border border-slate-200 rounded px-2.5 py-1 text-xs font-mono text-slate-500"
                    />
                  </div>
                )}
              </div>
            </div>

            {/* Launch Training Button */}
            <div className="pt-2 flex items-center justify-between">
              <div className="text-[11px] text-slate-500">
                Random Seed: <strong className="font-mono text-slate-800">42</strong> (Stratified, Unbiased)
              </div>
              <button
                onClick={handleStartTraining}
                disabled={isTraining}
                className="bg-purple-600 hover:bg-purple-500 text-white text-xs font-semibold px-5 py-2.5 rounded-lg flex items-center space-x-2 transition-colors shadow-sm disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>{isTraining ? 'Training in Progress...' : 'Start Model Training'}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Right Column: Real-Time Training Progress & Console (5 Cols) */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center space-x-2">
                <Terminal className="w-4 h-4 text-purple-600" />
                <h4 className="text-sm font-bold text-slate-900">Training Monitor</h4>
              </div>
              {isTraining && (
                <button
                  onClick={handleCancelJob}
                  className="bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 text-xs font-semibold px-2.5 py-1 rounded flex items-center space-x-1"
                >
                  <Square className="w-3 h-3 fill-current text-rose-600" />
                  <span>Cancel Job</span>
                </button>
              )}
            </div>

            {/* Job Status Banner */}
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700">Status:</span>
                <span
                  className={`font-mono text-[11px] font-bold px-2 py-0.5 rounded-full ${
                    jobStatus?.status === 'completed'
                      ? 'bg-emerald-100 text-emerald-800'
                      : jobStatus?.status === 'training'
                      ? 'bg-blue-100 text-blue-800 animate-pulse'
                      : jobStatus?.status === 'failed'
                      ? 'bg-rose-100 text-rose-800'
                      : 'bg-slate-100 text-slate-600'
                  }`}
                >
                  {(jobStatus?.status || 'IDLE').toUpperCase()}
                </span>
              </div>

              {/* Progress Bar */}
              <div>
                <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                  <span>Overall Progress</span>
                  <span className="font-mono font-bold text-slate-800">
                    {jobStatus ? `${jobStatus.progress_percent.toFixed(0)}%` : '0%'}
                  </span>
                </div>
                <div className="w-full bg-slate-100 rounded-full h-2.5 overflow-hidden">
                  <div
                    className="bg-purple-600 h-2.5 rounded-full transition-all duration-300"
                    style={{ width: `${jobStatus?.progress_percent || 0}%` }}
                  ></div>
                </div>
              </div>

              {/* Epoch & Loss Telemetry */}
              <div className="grid grid-cols-2 gap-2 text-xs pt-1">
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                  <span className="text-[10px] text-slate-400 font-semibold uppercase block">Current Epoch</span>
                  <span className="text-base font-bold text-slate-800 font-mono">
                    {jobStatus ? `${jobStatus.current_epoch} / ${jobStatus.total_epochs}` : '—'}
                  </span>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
                  <span className="text-[10px] text-slate-400 font-semibold uppercase block">Step Loss</span>
                  <span className="text-base font-bold text-purple-700 font-mono">
                    {jobStatus?.current_loss !== null && jobStatus?.current_loss !== undefined
                      ? jobStatus.current_loss.toFixed(4)
                      : '—'}
                  </span>
                </div>
              </div>
            </div>

            {/* Live Terminal Log Stream */}
            <div>
              <span className="text-[11px] font-semibold text-slate-600 block mb-1">Console Output:</span>
              <div className="bg-slate-950 text-slate-200 font-mono text-[11px] p-3 rounded-lg h-56 overflow-y-auto leading-relaxed border border-slate-800">
                {logs ? (
                  <pre className="whitespace-pre-wrap">{logs}</pre>
                ) : (
                  <span className="text-slate-500 italic">Awaiting training launch...</span>
                )}
                <div ref={logsEndRef} />
              </div>
            </div>

            {/* Next Step Action Callout */}
            {jobStatus?.status === 'completed' && (
              <div className="bg-emerald-50 border border-emerald-200 p-3 rounded-lg text-xs space-y-2">
                <div className="flex items-center space-x-1.5 text-emerald-800 font-bold">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  <span>Adapter Trained & Checkpointed Successfully!</span>
                </div>
                <button
                  onClick={() => onNavigate('evaluation')}
                  className="w-full bg-emerald-600 hover:bg-emerald-500 text-white font-semibold py-1.5 px-3 rounded text-xs flex items-center justify-center space-x-1.5 transition-colors"
                >
                  <span>Proceed to Phase 3: Model Evaluation →</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
