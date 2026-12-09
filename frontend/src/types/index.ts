export interface ColumnInfo {
  name: string;
  dtype: string;
  missing_count: number;
  missing_percentage: number;
  unique_count: number;
  sample_values: any[];
}

export interface DatasetSummary {
  id: string;
  name: string;
  filename: string;
  file_size_bytes: number;
  file_size_mb: number;
  row_count: number;
  columns: string[];
  column_details: ColumnInfo[];
  text_column?: string;
  target_column?: string;
  task_type?: string;
  label_distribution: Record<string, number>;
  is_cleaned: boolean;
  cleaning_history: string[];
  created_at: string;
  updated_at: string;
}

export interface DatasetPreview {
  id: string;
  name: string;
  total_rows: number;
  columns: string[];
  rows: Record<string, any>[];
}

export interface CleanStepOptions {
  handle_missing: boolean;
  missing_strategy: string;
  handle_duplicates: boolean;
  duplicate_subset: string;
  handle_outliers: boolean;
  min_char_length: number;
  max_char_length: number;
  remove_outliers: boolean;
  normalize_whitespace: boolean;
  remove_html: boolean;
  lowercase: boolean;
  remove_urls: boolean;
  preserve_punctuation: boolean;
  encode_labels: boolean;
  text_column: string;
  target_column: string;
}

export interface CleaningResult {
  dataset_id: string;
  cleaned_dataset_id: string;
  original_row_count: number;
  cleaned_row_count: number;
  rows_removed: number;
  missing_removed: number;
  duplicates_removed: number;
  outliers_flagged: number;
  label_mapping: Record<string, string>;
  cleaning_log: string[];
  summary_stats: {
    avg_char_length: number;
    median_char_length: number;
    min_char_length: number;
    max_char_length: number;
  };
}

export interface SplitRequest {
  train_ratio: number;
  val_ratio: number;
  test_ratio: number;
  random_seed: number;
  stratified: boolean;
  small_data_subset_size?: number | null;
}

export interface SplitResult {
  id: string;
  dataset_id: string;
  train_ratio: number;
  val_ratio: number;
  test_ratio: number;
  train_count: number;
  val_count: number;
  test_count: number;
  random_seed: number;
  stratified: boolean;
  split_files: {
    train: string;
    val: string;
    test: string;
  };
  class_distribution: Record<string, Record<string, number>>;
  created_at: string;
}

export interface FoundationModelInfo {
  id: string;
  name: string;
  family: string;
  total_params: number;
  base_params: number;
  max_length: number;
  recommended_max_length: number;
  lora_target_modules: string[];
  description: string;
  is_cached?: boolean;
}

export interface Hyperparameters {
  lora_r: number;
  lora_alpha: number;
  lora_dropout: number;
  target_modules?: string[];
  learning_rate: number;
  epochs: number;
  batch_size: number;
  weight_decay: number;
  warmup_ratio: number;
  max_length: number;
  seed: number;
  fp16: boolean;
}

export interface ExperimentCreate {
  name: string;
  base_model: string;
  method: 'lora' | 'head_tuning' | 'full_finetune';
  dataset_id: string;
  split_id: string;
  train_sample_size?: number | null;
  hyperparameters: Hyperparameters;
}

export interface EpochMetric {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_accuracy: number;
  val_macro_f1: number;
  val_weighted_f1: number;
  duration_seconds: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface TestMetrics {
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  per_class: Record<string, {
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  confusion_matrix: ConfusionMatrixData;
  misclassified_examples: Array<{
    text: string;
    actual_label: string;
    predicted_label: string;
  }>;
}

export interface Experiment {
  id: string;
  name: string;
  base_model: string;
  method: 'lora' | 'head_tuning' | 'full_finetune';
  dataset_id: string;
  split_id: string;
  train_sample_size?: number | null;
  hyperparameters: Hyperparameters;
  trainable_params?: number;
  total_params?: number;
  trainable_percentage?: number;
  training_duration_seconds?: number;
  peak_memory_mb?: number;
  status: 'queued' | 'training' | 'completed' | 'failed' | 'cancelled';
  epoch_metrics: EpochMetric[];
  validation_accuracy?: number;
  validation_macro_f1?: number;
  test_accuracy?: number;
  test_macro_f1?: number;
  test_weighted_f1?: number;
  test_metrics?: TestMetrics;
  adapter_path?: string;
  report_path?: string;
  created_at: string;
  updated_at: string;
}

export interface TrainingJobStatus {
  id: string;
  experiment_id: string;
  status: string;
  current_epoch: number;
  total_epochs: number;
  current_step: number;
  total_steps: number;
  current_loss?: number;
  current_val_f1?: number;
  progress_percent: number;
  logs: string;
  error_message?: string;
  created_at: string;
  updated_at: string;
}

export interface PredictionScore {
  label: string;
  score: number;
}

export interface PredictionResult {
  text: string;
  predicted_label: string;
  confidence: number;
  probabilities: PredictionScore[];
}

export interface HardwareInfo {
  cuda_available: boolean;
  device_name: string;
  device_type: string;
  total_memory_mb: number;
  recommended_batch_size: number;
  recommended_fp16: boolean;
}
