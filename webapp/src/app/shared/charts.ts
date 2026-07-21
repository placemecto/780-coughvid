import { EChartsOption } from 'echarts';
import { Distribution, EmbeddingComparison, ModelResult, Point, ResearchData } from '../data/research-data';

const text = '#b5b5b5';
const grid = '#2d2d2d';
// Okabe–Ito-inspired colors remain distinct for common forms of color-vision deficiency.
const palette = ['#56b4e9', '#e69f00', '#009e73', '#d55e00', '#cc79a7'];
const common = {
  backgroundColor: 'transparent', color: palette,
  textStyle: { color: text, fontFamily: 'system-ui, sans-serif' },
  tooltip: { trigger: 'axis' as const, backgroundColor: '#111', borderColor: '#666', textStyle: { color: '#fff' } },
  aria: { enabled: true, decal: { show: true } },
  animation: false,
};
const axis = (name: string) => ({
  type: 'value' as const, name, nameTextStyle: { color: text }, axisLabel: { color: text },
  axisLine: { lineStyle: { color: '#555' } }, splitLine: { lineStyle: { color: grid } },
});
const line = (name: string, data: Point[], index = 0) => ({
  name, type: 'line' as const, data, showSymbol: false, symbol: index % 2 ? 'diamond' : 'circle',
  lineStyle: { width: 2, type: (['solid', 'dashed', 'dotted'] as const)[index % 3] },
});
export function curveOptions(kind: 'roc' | 'pr', models: ModelResult[]): EChartsOption {
  const roc = kind === 'roc';
  const series = models.map((model, i) => line(
    `${model.name} (${(roc ? model.metrics.roc_auc : model.metrics.average_precision).toFixed(3)})`,
    roc ? model.roc : model.precision_recall, i,
  ));
  if (roc) series.push(line('Chance', [[0, 0], [1, 1]], models.length));
  else {
    const [[tn, fp], [fn, tp]] = models[0].confusion_matrix;
    const prevalence = (fn + tp) / (tn + fp + fn + tp);
    series.push(line(`Prevalence (${prevalence.toFixed(3)})`, [[0, prevalence], [1, prevalence]], models.length));
  }
  return { ...common, legend: { type: 'scroll', top: 0, textStyle: { color: text } }, grid: { left: 58, right: 22, top: 66, bottom: 48 },
    xAxis: { ...axis(roc ? 'False-positive rate' : 'Recall'), min: 0, max: 1 },
    yAxis: { ...axis(roc ? 'True-positive rate' : 'Precision'), min: 0, max: 1 }, series };
}
export function confusionOptions(matrix: number[][]): EChartsOption {
  const data = matrix.flatMap((row, actual) => row.map((value, predicted) => [predicted, actual, value]));
  return { ...common, tooltip: { ...common.tooltip, formatter: (p: any) => `${p.name}: ${p.value[2]} recordings` },
    grid: { left: 85, right: 25, top: 35, bottom: 65 },
    xAxis: { type: 'category', name: 'Predicted', data: ['Healthy', 'COVID-19'], axisLabel: { color: text }, axisLine: { lineStyle: { color: '#555' } } },
    yAxis: { type: 'category', name: 'Actual', data: ['Healthy', 'COVID-19'], axisLabel: { color: text }, axisLine: { lineStyle: { color: '#555' } } },
    visualMap: { show: false, min: 0, max: Math.max(...matrix.flat()), inRange: { color: ['#162033', '#56b4e9', '#f0e442'] } },
    series: [{ name: 'Recordings', type: 'heatmap', data, label: { show: true, color: '#050505', textBorderColor: '#fff', textBorderWidth: 2 } }] };
}
export function classPerformanceOptions(model: ModelResult): EChartsOption {
  const [[tn, fp], [fn, tp]] = model.confusion_matrix;
  const ratio = (numerator: number, denominator: number) => denominator ? numerator / denominator : 0;
  const healthyPrecision = ratio(tn, tn + fn); const healthyRecall = ratio(tn, tn + fp);
  const covidPrecision = ratio(tp, tp + fp); const covidRecall = ratio(tp, tp + fn);
  const f1 = (precision: number, recall: number) => ratio(2 * precision * recall, precision + recall);
  return { ...common, legend: { top: 0, textStyle: { color: text } }, grid: { left: 58, right: 20, top: 58, bottom: 48 },
    xAxis: { type: 'category', data: ['Precision', 'Recall', 'F1'], axisLabel: { color: text }, axisLine: { lineStyle: { color: '#555' } } },
    yAxis: { ...axis('Score'), min: 0, max: 1 },
    series: [
      { name: 'Healthy', type: 'bar', data: [healthyPrecision, healthyRecall, f1(healthyPrecision, healthyRecall)] },
      { name: 'COVID-19', type: 'bar', data: [covidPrecision, covidRecall, f1(covidPrecision, covidRecall)] },
    ] };
}
function perClassMetrics(model: ModelResult) {
  const [[tn, fp], [fn, tp]] = model.confusion_matrix;
  const ratio = (numerator: number, denominator: number) => denominator ? numerator / denominator : 0;
  const values = (correct: number, falsePositive: number, falseNegative: number) => {
    const precision = ratio(correct, correct + falsePositive);
    const recall = ratio(correct, correct + falseNegative);
    return [precision, recall, ratio(2 * precision * recall, precision + recall)];
  };
  return { healthy: values(tn, fn, fp), covid: values(tp, fp, fn) };
}
export function embeddingClassPerformanceOptions(comparison: EmbeddingComparison): EChartsOption {
  const hear = perClassMetrics(comparison.hear); const wav = perClassMetrics(comparison.wav2vec2);
  return { ...common, legend: { top: 0, textStyle: { color: text } }, grid: { left: 58, right: 20, top: 82, bottom: 48 },
    xAxis: { type: 'category', data: ['Precision', 'Recall', 'F1'], axisLabel: { color: text }, axisLine: { lineStyle: { color: '#555' } } },
    yAxis: { ...axis('Score'), min: 0, max: 1 },
    series: [
      { name: 'HeAR · healthy', type: 'bar', data: hear.healthy },
      { name: 'HeAR · COVID-19', type: 'bar', data: hear.covid },
      { name: 'Wav2Vec2 · healthy', type: 'bar', data: wav.healthy },
      { name: 'Wav2Vec2 · COVID-19', type: 'bar', data: wav.covid },
    ] };
}
export function distributionOptions(distributions: Distribution[], threshold: number): EChartsOption {
  return { ...common, legend: { top: 0, textStyle: { color: text } }, grid: { left: 58, right: 20, top: 56, bottom: 50 },
    xAxis: axis('Model score'), yAxis: { ...axis('Within-class share'), axisLabel: { color: text, formatter: (value: number) => `${Math.round(value * 100)}%` } },
    series: distributions.map((item, i) => {
      const total = item.counts.reduce((sum, count) => sum + count, 0);
      return {
        name: item.label, type: 'line', symbol: i ? 'diamond' : 'circle', step: 'middle',
        data: item.bins.map((bin, j) => [bin, item.counts[j] / total]),
        lineStyle: { type: i ? 'dashed' : 'solid' }, areaStyle: { opacity: i ? .08 : .16 },
        markLine: i ? undefined : {
          symbol: 'none', label: { formatter: `Threshold ${threshold.toFixed(3)}`, color: '#fff' },
          lineStyle: { color: '#fff', type: 'dotted' }, data: [{ xAxis: threshold }],
        },
      };
    }) };
}
export function thresholdOptions(model: ModelResult): EChartsOption {
  return { ...common, legend: { top: 0, textStyle: { color: text } }, grid: { left: 58, right: 20, top: 62, bottom: 48 },
    xAxis: axis('Threshold'), yAxis: { ...axis('Validation score'), min: 0, max: 1 },
    series: [line('Macro F1', model.threshold_curves.macro_f1, 0), line('COVID recall', model.threshold_curves.covid_recall, 1), line('COVID precision', model.threshold_curves.covid_precision, 2)].map((item, i) => i ? item : ({ ...item, markLine: { symbol: 'none', lineStyle: { color: '#fff', type: 'dotted' }, label: { color: '#fff', formatter: `Selected ${model.threshold.toFixed(3)}` }, data: [{ xAxis: model.threshold }] } })) };
}
export function historyOptions(model: ModelResult, metric: 'loss' | 'auc' | 'pr_auc'): EChartsOption {
  const history = model.history!; const title = metric === 'loss' ? 'Loss' : metric === 'auc' ? 'ROC-AUC' : 'PR-AUC';
  const train = history.epoch.map((epoch, i): Point => [epoch, history[metric][i]]);
  const validation = history.epoch.map((epoch, i): Point => [epoch, history[`val_${metric}`][i]]);
  return { ...common, legend: { top: 0, textStyle: { color: text } }, grid: { left: 58, right: 20, top: 58, bottom: 48 },
    xAxis: axis('Epoch'), yAxis: axis(title), series: [line('Training', train, 0), line('Validation', validation, 1)] };
}
export function embeddingHistoryOptions(comparison: EmbeddingComparison, metric: 'loss' | 'auc' | 'pr_auc'): EChartsOption {
  const points = (model: ModelResult, key: string) => model.history!.epoch.map(
    (epoch, i): Point => [epoch, model.history![key][i]]
  );
  const title = metric === 'loss' ? 'Loss' : metric === 'auc' ? 'ROC-AUC' : 'PR-AUC';
  return { ...common, legend: { top: 0, textStyle: { color: text } }, grid: { left: 58, right: 20, top: 82, bottom: 48 },
    xAxis: axis('Epoch'), yAxis: axis(title), series: [
      line('HeAR training', points(comparison.hear, metric), 0),
      line('HeAR validation', points(comparison.hear, `val_${metric}`), 1),
      line('Wav2Vec2 training', points(comparison.wav2vec2, metric), 2),
      line('Wav2Vec2 validation', points(comparison.wav2vec2, `val_${metric}`), 3),
    ] };
}
export function metricBarOptions(data: ResearchData): EChartsOption {
  const keys = ['accuracy', 'balanced_accuracy', 'macro_f1', 'roc_auc', 'average_precision'] as const;
  const results = Object.values(data.embedding_comparisons).flatMap(comparison => [
    { name: `HeAR · ${comparison.hear.name}`, result: comparison.hear },
    { name: `Wav2Vec2 · ${comparison.wav2vec2.name}`, result: comparison.wav2vec2 },
  ]);
  return { ...common, legend: { type: 'scroll', top: 0, textStyle: { color: text } }, grid: { left: 52, right: 15, top: 66, bottom: 76 },
    xAxis: { type: 'category', data: ['Accuracy', 'Balanced acc.', 'Macro F1', 'ROC-AUC', 'Avg. precision'], axisLabel: { color: text, rotate: 24 }, axisLine: { lineStyle: { color: '#555' } } },
    yAxis: { ...axis('Score'), min: 0, max: 1 }, series: results.map(({ name, result }, i) => ({ name, type: 'bar', data: keys.map(k => result.metrics[k]), itemStyle: { color: palette[i % palette.length], decal: { symbol: i % 3 === 1 ? 'rect' : i % 3 === 2 ? 'triangle' : 'circle', dashArrayX: i ? [1, 2] : [1, 0], dashArrayY: [2, 3] } } })) };
}
export function covidBarOptions(data: ResearchData): EChartsOption {
  const keys = ['covid_precision', 'covid_recall', 'covid_f1'] as const;
  const results = Object.values(data.embedding_comparisons).flatMap(comparison => [
    { name: `HeAR · ${comparison.hear.name}`, result: comparison.hear },
    { name: `Wav2Vec2 · ${comparison.wav2vec2.name}`, result: comparison.wav2vec2 },
  ]);
  return { ...common, legend: { type: 'scroll', top: 0, textStyle: { color: text } }, grid: { left: 52, right: 15, top: 66, bottom: 50 },
    xAxis: { type: 'category', data: ['Precision', 'Recall', 'F1'], axisLabel: { color: text }, axisLine: { lineStyle: { color: '#555' } } },
    yAxis: { ...axis('COVID-19 score'), min: 0, max: .5 }, series: results.map(({ name, result }, i) => ({ name, type: 'bar', data: keys.map(k => result.metrics[k]), itemStyle: { color: palette[i % palette.length] } })) };
}
