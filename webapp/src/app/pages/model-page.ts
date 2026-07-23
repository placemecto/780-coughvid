import { AsyncPipe, KeyValuePipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { ActivatedRoute } from '@angular/router';
import { EmbeddingComparison, Metrics, ModelKey, ModelResult } from '../data/research-data';
import { ResearchDataService } from '../data/research-data.service';
import { ChartCard } from '../shared/chart-card';
import { configValue, metric, metricLabels } from '../shared/format';
import { confusionOptions, curveOptions, distributionOptions, embeddingClassPerformanceOptions, embeddingHistoryOptions, thresholdOptions } from '../shared/charts';

interface ModelCopy {
  eyebrow: string; headline: string; rationale: string;
}

const copy: Record<ModelKey, ModelCopy> = {
  logistic_regression: {
    eyebrow: 'Model results', headline: 'Logistic regression',
    rationale: 'Logistic regression asks whether COVID-19 and healthy cough embeddings are separated by one linear boundary. We standardize each representation using its training split, use SMOTE to generate synthetic COVID-19 training examples until the classes are balanced, and fit an L2-penalized SAGA model. Validation and test recordings are never oversampled.',
  },
  svm: {
    eyebrow: 'Model results', headline: 'RBF support vector machine',
    rationale: 'The radial-basis SVM can bend its decision boundary around nonlinear structure in the embedding space. Balanced class weights and validation-selected score thresholding make minority-class performance—not raw accuracy—the central concern.',
  },
  mlp: {
    eyebrow: 'Model results', headline: 'Keras multilayer perceptron',
    rationale: 'The multilayer perceptron learns nonlinear combinations of either HeAR or Wav2Vec2 dimensions using two dense layers, GELU activations, dropout, and weight decay. Early stopping monitors validation PR-AUC to constrain overfitting on the imbalanced cohort.',
  },
};

export function hasLearningCurves(modelKey: ModelKey, comparison: EmbeddingComparison): boolean {
  return modelKey === 'mlp' && comparison.hear.history !== null && comparison.wav2vec2.history !== null;
}

@Component({
  selector: 'app-model-page', imports: [AsyncPipe, KeyValuePipe, ChartCard], changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
  <article class="page">
    <p class="eyebrow">{{ content.eyebrow }}</p><h1>{{ content.headline }}</h1><p class="lede">{{ content.rationale }}</p><p class="project-meta">Compared inputs: HeAR (512 dimensions) and Wav2Vec2 (768 dimensions)</p>
    @if (data.state$ | async; as state) {
      @if (state.status === 'loading') { <p class="muted" role="status">Loading model results…</p> }
      @else if (state.status === 'error') { <div class="error" role="alert"><h2>Results unavailable</h2><p>The exported research data could not be loaded.</p></div> }
      @else {
        @let comparison = state.data.embedding_comparisons[modelKey];
        @let hear = comparison.hear;
        @let wav = comparison.wav2vec2;
        <section class="section"><p class="eyebrow">Evaluation</p><h2>Held-out test results</h2>
          <div class="grid">
            @for (metricKey of headlineMetrics; track metricKey) {
              <div class="panel"><p class="eyebrow">{{ labels[metricKey] }}</p><div class="paired-stats"><div><span>HeAR</span><strong>{{ displayMetric(metricKey, hear.metrics[metricKey]) }}</strong></div><div><span>Wav2Vec2</span><strong>{{ displayMetric(metricKey, wav.metrics[metricKey]) }}</strong></div></div><p class="muted">{{ metricExplanation(metricKey) }}</p></div>
            }
          </div>
          <div class="table-wrap"><table><thead><tr><th>Metric</th><th>HeAR</th><th>Wav2Vec2</th></tr></thead><tbody>@for (metricKey of metricRows; track metricKey) { <tr><td>{{ labels[metricKey] }}</td><td>{{ format(hear.metrics[metricKey]) }}</td><td>{{ format(wav.metrics[metricKey]) }}</td></tr> }</tbody></table></div>
          <p class="result-summary"><strong>Embedding comparison.</strong> {{ comparisonText(comparison) }}</p>
        </section>
        <section class="section"><p class="eyebrow">Model specification</p><h2>Configuration</h2><p class="section-intro">The classifier settings are held constant across representations. Each embedding receives its own validation-selected macro-F1 threshold; neither threshold uses test labels.</p>
          @if (modelKey === 'logistic_regression') { <p class="section-intro">The scaler is fitted only on the original training features and then applied unchanged to validation and test features. SMOTE runs afterward on the scaled training split only, preserving every healthy example while synthesizing minority-class neighbors. The model reports probabilities, and its final classification cutoff is selected on validation macro-F1 before held-out testing.</p> }
          <div class="table-wrap"><table><thead><tr><th>Representation</th><th>Dimensions</th><th>Selected threshold</th></tr></thead><tbody><tr><td>HeAR</td><td>512</td><td>{{ hear.threshold.toFixed(3) }}</td></tr><tr><td>Wav2Vec2</td><td>768</td><td>{{ wav.threshold.toFixed(3) }}</td></tr></tbody></table></div>
          <div class="table-wrap"><table><thead><tr><th>Shared setting</th><th>Value</th></tr></thead><tbody>@for (entry of hear.config | keyvalue; track entry.key) { <tr><td>{{ entry.key.replaceAll('_', ' ') }}</td><td>{{ config(entry.value) }}</td></tr> }</tbody></table></div>
        </section>
        <section class="section"><p class="eyebrow">Evaluation details</p><h2>Diagnostic visualizations</h2><div class="chart-grid">
          <app-chart-card title="HeAR confusion matrix" [options]="confusion(hear)" description="HeAR actual and predicted healthy and COVID-19 test recordings." [interpretation]="confusionText('HeAR', hear)" />
          <app-chart-card title="Wav2Vec2 confusion matrix" [options]="confusion(wav)" description="Wav2Vec2 actual and predicted healthy and COVID-19 test recordings." [interpretation]="confusionText('Wav2Vec2', wav)" />
          <app-chart-card title="Performance by class" [options]="classPerformance(comparison)" description="Healthy and COVID-19 precision, recall, and F1 for both embedding representations." [interpretation]="classPerformanceText(comparison)" />
          <app-chart-card title="ROC curves" [options]="roc(comparison)" description="HeAR and Wav2Vec2 receiver operating characteristic curves with a chance reference." [interpretation]="curveText('ROC-AUC', hear.metrics.roc_auc, wav.metrics.roc_auc)" />
          <app-chart-card title="Precision–recall curves" [options]="pr(comparison)" description="HeAR and Wav2Vec2 COVID-19 precision–recall curves with test prevalence as a reference." [interpretation]="curveText('average precision', hear.metrics.average_precision, wav.metrics.average_precision)" />
          <app-chart-card title="HeAR score distribution" [options]="distribution(hear)" description="Within-class HeAR score distributions and selected threshold." [interpretation]="distributionText('HeAR', hear)" />
          <app-chart-card title="Wav2Vec2 score distribution" [options]="distribution(wav)" description="Within-class Wav2Vec2 score distributions and selected threshold." [interpretation]="distributionText('Wav2Vec2', wav)" />
          <app-chart-card title="HeAR threshold tradeoff" [options]="threshold(hear)" description="HeAR validation macro-F1, COVID-19 precision, and COVID-19 recall across thresholds." [interpretation]="thresholdText('HeAR', hear)" />
          <app-chart-card title="Wav2Vec2 threshold tradeoff" [options]="threshold(wav)" description="Wav2Vec2 validation macro-F1, COVID-19 precision, and COVID-19 recall across thresholds." [interpretation]="thresholdText('Wav2Vec2', wav)" />
        </div></section>
        @if (showLearningCurves(modelKey, comparison)) {
          <section class="section"><p class="eyebrow">Optimization</p><h2>Training history</h2><p class="section-intro">Both networks use the same architecture and training settings. Early stopping monitors validation PR-AUC independently for each representation, so the runs can stop at different epochs.</p><div class="chart-grid">
            <app-chart-card title="Binary cross-entropy" [options]="history(comparison, 'loss')" description="HeAR and Wav2Vec2 training and validation loss across MLP epochs." interpretation="Training loss continues to improve after validation performance levels off. The divergence indicates overfitting in both representations." />
            <app-chart-card title="ROC-AUC by epoch" [options]="history(comparison, 'auc')" description="HeAR and Wav2Vec2 training and validation ROC-AUC across MLP epochs." interpretation="HeAR reaches the stronger held-out ROC-AUC. Training AUC is substantially higher than validation AUC for both inputs." />
            <app-chart-card title="PR-AUC by epoch" [options]="history(comparison, 'pr_auc')" description="HeAR and Wav2Vec2 training and validation precision–recall AUC across MLP epochs." interpretation="Validation PR-AUC determines early stopping because it is sensitive to performance on the minority COVID-19 class." />
          </div></section>
        }
      }
    }
  </article>`
})
export class ModelPage {
  protected readonly data = inject(ResearchDataService);
  protected readonly modelKey = inject(ActivatedRoute).snapshot.data['model'] as ModelKey;
  protected readonly content = copy[this.modelKey]; protected readonly labels = metricLabels;
  protected readonly showLearningCurves = hasLearningCurves;
  protected readonly headlineMetrics: Array<keyof Metrics> = ['accuracy', 'balanced_accuracy', 'macro_f1', 'roc_auc'];
  protected readonly metricRows: Array<keyof Metrics> = ['accuracy', 'balanced_accuracy', 'macro_f1', 'roc_auc', 'average_precision', 'covid_precision', 'covid_recall', 'covid_f1'];
  protected format = metric; protected config = configValue;
  protected displayMetric(key: keyof Metrics, value: number) { return key === 'accuracy' || key === 'balanced_accuracy' ? `${(value * 100).toFixed(1)}%` : this.format(value); }
  protected metricExplanation(key: keyof Metrics) { return ({ accuracy: 'Overall correctness; sensitive to the healthy majority.', balanced_accuracy: 'Healthy and COVID-19 recall receive equal weight.', macro_f1: 'Healthy and COVID-19 F1 receive equal weight.', roc_auc: 'Ranking across all thresholds; 0.500 is chance.' } as Partial<Record<keyof Metrics, string>>)[key] ?? ''; }
  protected confusion = (m: ModelResult) => confusionOptions(m.confusion_matrix);
  protected classPerformance = embeddingClassPerformanceOptions;
  private namedModels(comparison: EmbeddingComparison): ModelResult[] { return [{ ...comparison.hear, name: 'HeAR' }, { ...comparison.wav2vec2, name: 'Wav2Vec2' }]; }
  protected roc = (comparison: EmbeddingComparison) => curveOptions('roc', this.namedModels(comparison));
  protected pr = (comparison: EmbeddingComparison) => curveOptions('pr', this.namedModels(comparison));
  protected distribution = (m: ModelResult) => distributionOptions(m.score_distribution, m.threshold);
  protected threshold = thresholdOptions; protected history = embeddingHistoryOptions;
  protected comparisonText(c: EmbeddingComparison) { return `HeAR has balanced accuracy ${this.format(c.hear.metrics.balanced_accuracy)} versus ${this.format(c.wav2vec2.metrics.balanced_accuracy)} for Wav2Vec2, ROC-AUC ${this.format(c.hear.metrics.roc_auc)} versus ${this.format(c.wav2vec2.metrics.roc_auc)}, and COVID-19 recall ${this.format(c.hear.metrics.covid_recall)} versus ${this.format(c.wav2vec2.metrics.covid_recall)}. Raw accuracy is ${this.format(c.hear.metrics.accuracy)} for HeAR and ${this.format(c.wav2vec2.metrics.accuracy)} for Wav2Vec2; this measure is dominated by the healthy majority.`; }
  protected curveText(label: string, hear: number, wav: number) { return `HeAR ${label} is ${this.format(hear)}, compared with ${this.format(wav)} for Wav2Vec2. The same recordings and split are used for both curves.`; }
  protected classPerformanceText(c: EmbeddingComparison) { return `HeAR COVID-19 recall is ${this.format(c.hear.metrics.covid_recall)} and F1 is ${this.format(c.hear.metrics.covid_f1)}. Wav2Vec2 COVID-19 recall is ${this.format(c.wav2vec2.metrics.covid_recall)} and F1 is ${this.format(c.wav2vec2.metrics.covid_f1)}. Both representations perform much better on healthy recordings.`; }
  protected confusionText(label: string, model: ModelResult) { const [[tn, fp], [fn, tp]] = model.confusion_matrix; return `${label} identifies ${tp} of ${tp + fn} COVID-19 recordings and misses ${fn}. It produces ${fp} false positives and ${tn} true negatives.`; }
  protected distributionText(label: string, model: ModelResult) { return `${label} scores overlap substantially between classes. The validation-selected threshold is ${model.threshold.toFixed(3)}.`; }
  protected thresholdText(label: string, model: ModelResult) { return `${label} uses a threshold of ${model.threshold.toFixed(3)}, selected on validation macro-F1. Changing the threshold trades COVID-19 recall against precision.`; }
}
