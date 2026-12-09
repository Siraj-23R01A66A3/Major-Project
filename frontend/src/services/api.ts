import axios from 'axios';
import {
  DatasetSummary,
  DatasetPreview,
  CleanStepOptions,
  CleaningResult,
  SplitRequest,
  SplitResult,
  FoundationModelInfo,
  HardwareInfo,
  Experiment,
  ExperimentCreate,
  TrainingJobStatus,
  PredictionResult,
  TestMetrics
} from '../types';

const api = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
});

export const DatasetsAPI = {
  list: async (): Promise<DatasetSummary[]> => {
    const res = await api.get('/datasets');
    return res.data;
  },
  get: async (id: string): Promise<DatasetSummary> => {
    const res = await api.get(`/datasets/${id}`);
    return res.data;
  },
  preview: async (id: string, limit = 20): Promise<DatasetPreview> => {
    const res = await api.get(`/datasets/${id}/preview?limit=${limit}`);
    return res.data;
  },
  upload: async (file: File, name?: string): Promise<any> => {
    const formData = new FormData();
    formData.append('file', file);
    if (name) formData.append('name', name);
    const res = await api.post('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return res.data;
  },
  updateConfig: async (id: string, text_col: string, target_col: string, task_type = 'text_classification'): Promise<any> => {
    const res = await api.post(`/datasets/${id}/config?text_col=${encodeURIComponent(text_col)}&target_col=${encodeURIComponent(target_col)}&task_type=${encodeURIComponent(task_type)}`);
    return res.data;
  },
  clean: async (id: string, options: CleanStepOptions): Promise<CleaningResult> => {
    const res = await api.post(`/datasets/${id}/clean`, options);
    return res.data;
  },
  visualizations: async (id: string): Promise<any> => {
    const res = await api.get(`/datasets/${id}/visualizations`);
    return res.data;
  },
  split: async (id: string, request: SplitRequest): Promise<SplitResult> => {
    const res = await api.post(`/datasets/${id}/split`, request);
    return res.data;
  },
  listSplits: async (id: string): Promise<SplitResult[]> => {
    const res = await api.get(`/datasets/${id}/splits`);
    return res.data;
  },
};

export const ModelsAPI = {
  list: async (): Promise<FoundationModelInfo[]> => {
    const res = await api.get('/models');
    return res.data;
  },
  status: async (modelId: string): Promise<FoundationModelInfo> => {
    const res = await api.get(`/models/${modelId}/status`);
    return res.data;
  },
  hardware: async (): Promise<HardwareInfo> => {
    const res = await api.get('/models/hardware/info');
    return res.data;
  },
};

export const ExperimentsAPI = {
  list: async (): Promise<Experiment[]> => {
    const res = await api.get('/experiments');
    return res.data;
  },
  get: async (id: string): Promise<Experiment> => {
    const res = await api.get(`/experiments/${id}`);
    return res.data;
  },
  create: async (payload: ExperimentCreate): Promise<Experiment> => {
    const res = await api.post('/experiments', payload);
    return res.data;
  },
  comparison: async (): Promise<any> => {
    const res = await api.get('/experiments/comparison/summary');
    return res.data;
  },
};

export const TrainingAPI = {
  start: async (experimentId: string): Promise<TrainingJobStatus> => {
    const res = await api.post('/training/start', { experiment_id: experimentId });
    return res.data;
  },
  status: async (jobId: string): Promise<TrainingJobStatus> => {
    const res = await api.get(`/training/${jobId}/status`);
    return res.data;
  },
  logs: async (jobId: string): Promise<{ logs: string }> => {
    const res = await api.get(`/training/${jobId}/logs`);
    return res.data;
  },
  cancel: async (jobId: string): Promise<TrainingJobStatus> => {
    const res = await api.post(`/training/${jobId}/cancel`);
    return res.data;
  },
};

export const EvaluationAPI = {
  evaluate: async (experimentId: string): Promise<TestMetrics> => {
    const res = await api.post(`/evaluation/${experimentId}`);
    return res.data;
  },
  results: async (experimentId: string): Promise<TestMetrics> => {
    const res = await api.get(`/evaluation/${experimentId}/results`);
    return res.data;
  },
};

export const PredictionsAPI = {
  predictSingle: async (experimentId: string, text: string): Promise<PredictionResult> => {
    const res = await api.post('/predictions', { experiment_id: experimentId, text });
    return res.data;
  },
  predictBatch: async (experimentId: string, texts: string[]): Promise<{ experiment_id: string; results: PredictionResult[]; total_processed: number }> => {
    const res = await api.post('/predictions/batch', { experiment_id: experimentId, texts });
    return res.data;
  },
};

export const ReportsAPI = {
  get: async (experimentId: string): Promise<any> => {
    const res = await api.get(`/reports/${experimentId}`);
    return res.data;
  },
  downloadReportUrl: (experimentId: string) => `/api/reports/${experimentId}/download`,
  downloadCleanedDatasetUrl: (datasetId: string) => `/api/downloads/cleaned/${datasetId}`,
  downloadConfusionMatrixUrl: (experimentId: string) => `/api/downloads/confusion-matrix/${experimentId}`,
};

export default api;
