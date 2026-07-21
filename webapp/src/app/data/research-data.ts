export type ModelKey = 'logistic_regression' | 'svm' | 'mlp';
export type Point = [number, number];

export interface Metrics {
  accuracy: number; balanced_accuracy: number; macro_f1: number; roc_auc: number;
  average_precision: number; covid_precision: number; covid_recall: number; covid_f1: number;
}
export interface SplitCount { healthy: number; covid: number; }
export interface Distribution { label: string; bins: number[]; counts: number[]; }
export interface TrainingHistory { epoch: number[]; loss: number[]; val_loss: number[]; auc: number[]; val_auc: number[]; pr_auc: number[]; val_pr_auc: number[]; [key: string]: number[]; }
export interface ModelResult {
  name: string; config: Record<string, unknown>; threshold: number; metrics: Metrics;
  confusion_matrix: number[][]; roc: Point[]; precision_recall: Point[];
  score_distribution: Distribution[];
  threshold_curves: { macro_f1: Point[]; covid_recall: Point[]; covid_precision: Point[]; };
  history: TrainingHistory | null;
}
export interface EmbeddingComparison { hear: ModelResult; wav2vec2: ModelResult; }
export interface ResearchData {
  schema_version: number;
  cohort: {
    quality_threshold: number;
    full: { total: number; healthy: number; covid: number; };
    filtered: { total: number; healthy: number; covid: number; };
    splits: { train: SplitCount; validation: SplitCount; test: SplitCount; };
  };
  baseline: { name: string; metrics: Metrics; confusion_matrix: number[][]; };
  models: Record<ModelKey, ModelResult>;
  embedding_comparisons: Record<ModelKey, EmbeddingComparison>;
}
