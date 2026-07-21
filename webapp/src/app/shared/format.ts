export const metricLabels: Record<string, string> = {
  accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', macro_f1: 'Macro F1',
  roc_auc: 'ROC-AUC', average_precision: 'Average precision', covid_precision: 'COVID precision',
  covid_recall: 'COVID recall', covid_f1: 'COVID F1',
};
export function metric(value: number): string { return value.toFixed(3); }
export function configValue(value: unknown): string {
  return Array.isArray(value) ? value.join(' → ') : String(value).replaceAll('_', ' ');
}
