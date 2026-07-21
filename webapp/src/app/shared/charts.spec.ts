import { ModelResult } from '../data/research-data';
import { classPerformanceOptions, curveOptions, distributionOptions } from './charts';

const model = {
  name: 'Example', metrics: { roc_auc: .67, average_precision: .24 },
  confusion_matrix: [[80, 10], [6, 4]], roc: [[0, 0], [1, 1]],
  precision_recall: [[0, 1], [1, .1]],
} as unknown as ModelResult;

describe('model chart context', () => {
  it('adds chance and prevalence references to threshold-independent curves', () => {
    const roc = curveOptions('roc', [model]) as any;
    const precisionRecall = curveOptions('pr', [model]) as any;
    expect(roc.series.map((series: any) => series.name)).toContain('Chance');
    expect(precisionRecall.series.map((series: any) => series.name)).toContain('Prevalence (0.100)');
  });

  it('normalizes score histograms within each class', () => {
    const options = distributionOptions([
      { label: 'healthy', bins: [0, 1], counts: [8, 2] },
      { label: 'COVID-19', bins: [0, 1], counts: [1, 4] },
    ], .5) as any;
    expect(options.series[0].data.map((point: number[]) => point[1])).toEqual([.8, .2]);
    expect(options.series[1].data.map((point: number[]) => point[1])).toEqual([.2, .8]);
  });

  it('derives healthy and COVID-19 class metrics from the confusion matrix', () => {
    const options = classPerformanceOptions(model) as any;
    expect(options.series[0].name).toBe('Healthy');
    expect(options.series[0].data[1]).toBeCloseTo(80 / 90);
    expect(options.series[1].name).toBe('COVID-19');
    expect(options.series[1].data[1]).toBeCloseTo(4 / 10);
  });
});
