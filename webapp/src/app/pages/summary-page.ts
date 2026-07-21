import { AsyncPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { ResearchData, ModelResult } from '../data/research-data';
import { ResearchDataService } from '../data/research-data.service';
import { ChartCard } from '../shared/chart-card';
import { confusionOptions, covidBarOptions, curveOptions, metricBarOptions } from '../shared/charts';
import { metric } from '../shared/format';

@Component({
  selector: 'app-summary-page', imports: [AsyncPipe, ChartCard], changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
  <article class="page"><p class="eyebrow">Results summary</p><h1>Classifier and embedding comparison</h1><p class="lede">The final experiment applies logistic regression, an RBF-SVM, and a Keras MLP separately to HeAR and Wav2Vec2 embeddings. All six combinations use the same recordings and held-out test split. The always-healthy baseline demonstrates why accuracy is insufficient for this imbalanced dataset.</p>
    @if (source.state$ | async; as state) {
      @if (state.status === 'loading') { <p role="status" class="muted">Loading comparison…</p> }
      @else if (state.status === 'error') { <div role="alert" class="error"><h2>Results unavailable</h2><p>The exported research data could not be loaded.</p></div> }
      @else {
        <section class="section"><p class="eyebrow">Model metrics</p><h2>Held-out test results</h2><div class="table-wrap"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Balanced acc.</th><th>Macro F1</th><th>ROC-AUC</th><th>Avg. precision</th><th>COVID F1</th></tr></thead><tbody>
          @for (entry of entries(state.data); track entry.embedding + entry.model) { <tr><td>{{ entry.model }} · {{ entry.embedding }}</td><td>{{ f(entry.result.metrics.accuracy) }}</td><td>{{ f(entry.result.metrics.balanced_accuracy) }}</td><td>{{ f(entry.result.metrics.macro_f1) }}</td><td>{{ f(entry.result.metrics.roc_auc) }}</td><td>{{ f(entry.result.metrics.average_precision) }}</td><td>{{ f(entry.result.metrics.covid_f1) }}</td></tr> }
          <tr><td>Always healthy</td><td>{{ f(state.data.baseline.metrics.accuracy) }}</td><td>{{ f(state.data.baseline.metrics.balanced_accuracy) }}</td><td>{{ f(state.data.baseline.metrics.macro_f1) }}</td><td>0.500</td><td>—</td><td>0.000</td></tr>
        </tbody></table></div>
          <div class="chart-grid"><app-chart-card title="All-model metric comparison" [options]="bars(state.data)" description="Grouped bars comparing five held-out metrics for all six classifier and embedding combinations." interpretation="Every classifier has higher balanced accuracy, ROC-AUC, and macro-F1 with HeAR. Wav2Vec2 often has higher raw accuracy because it predicts the healthy majority more frequently." />
          <app-chart-card title="COVID-19 class comparison" [options]="covidBars(state.data)" description="COVID-19 precision, recall, and F1 for all classifier and embedding combinations." interpretation="HeAR provides higher COVID-19 recall and F1 for each classifier. None of the six combinations recalls more than 35.2% of positive test recordings." /></div>
        </section>
        <section class="section"><p class="eyebrow">Threshold-independent metrics</p><h2>ROC and precision–recall curves</h2><div class="chart-grid">
          <app-chart-card title="Combined ROC curves" [options]="roc(state.data)" description="ROC curves for all six classifier and embedding combinations and a chance reference." interpretation="HeAR is above its Wav2Vec2 counterpart for each classifier. HeAR RBF-SVM has the highest ROC-AUC at 0.676; the best Wav2Vec2 ROC-AUC is 0.633." />
          <app-chart-card title="Combined precision–recall curves" [options]="pr(state.data)" description="COVID-19 precision–recall curves for all six classifier and embedding combinations." interpretation="HeAR logistic regression has the highest average precision at 0.251. Wav2Vec2 average precision ranges from 0.162 to 0.179." />
        </div></section>
        <section class="section"><p class="eyebrow">Error profiles</p><h2>Confusion matrices at selected thresholds</h2><div class="chart-grid">
          @for (entry of entries(state.data); track entry.embedding + entry.model) { <app-chart-card [title]="entry.model + ' · ' + entry.embedding" kicker="Confusion matrix" [options]="confusion(entry.result)" [description]="'Actual and predicted test labels for ' + entry.model + ' using ' + entry.embedding + '.'" [interpretation]="matrixText(entry.result)" /> }
          <app-chart-card title="Always healthy" kicker="Baseline confusion matrix" [options]="baselineConfusion(state.data)" description="Confusion matrix for a classifier that predicts every test recording as healthy." interpretation="The baseline gets 883 of 988 examples right and therefore reaches 0.894 accuracy—but it misses all 105 COVID-19 recordings. Its balanced accuracy is 0.500 and COVID recall is zero." />
        </div></section>
        <section class="section conclusion"><p class="eyebrow">Conclusion</p><h2>HeAR performs better, but results do not support diagnostic use</h2><p class="lede">HeAR outperforms Wav2Vec2 for every classifier on balanced accuracy, macro-F1, ROC-AUC, average precision, and COVID-19 recall. The strongest combination is HeAR with the RBF-SVM, followed closely by HeAR logistic regression. Score overlap remains substantial, COVID-19 recall is low, and the labels and recordings come from a crowdsourced cohort. The comparison supports using health-acoustic rather than speech-oriented embeddings for further study, but it does not establish that cough audio can diagnose COVID-19.</p></section>
      }
    }
  </article>`
})
export class SummaryPage {
  protected readonly source = inject(ResearchDataService); protected f = metric;
  protected entries(data: ResearchData) { return Object.values(data.embedding_comparisons).flatMap(comparison => [
    { model: comparison.hear.name, embedding: 'HeAR', result: comparison.hear },
    { model: comparison.wav2vec2.name, embedding: 'Wav2Vec2', result: comparison.wav2vec2 },
  ]); }
  protected bars = metricBarOptions; protected covidBars = covidBarOptions;
  protected curveModels(data: ResearchData) { return this.entries(data).map(entry => ({ ...entry.result, name: `${entry.embedding} · ${entry.model}` })); }
  protected roc = (d: ResearchData) => curveOptions('roc', this.curveModels(d));
  protected pr = (d: ResearchData) => curveOptions('pr', this.curveModels(d));
  protected confusion = (m: ModelResult) => confusionOptions(m.confusion_matrix);
  protected baselineConfusion = (d: ResearchData) => confusionOptions(d.baseline.confusion_matrix);
  protected matrixText(m: ModelResult) { const [[tn, fp], [fn, tp]] = m.confusion_matrix; return `${tp} true positives and ${fn} missed COVID-19 recordings, alongside ${fp} false positives and ${tn} true negatives.`; }
}
