import { AsyncPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { ResearchDataService } from '../data/research-data.service';

@Component({
  selector: 'app-about-page', imports: [AsyncPipe], changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
  <article class="page">
    <p class="eyebrow">Project overview</p>
    <h1>Distinguishing COVID-19 from healthy coughs</h1>
    <p class="lede">This project evaluates whether learned audio embeddings from CoughVID recordings can distinguish healthy and COVID-19-labeled coughs. The final experiment compares HeAR and Wav2Vec2 inputs across the same three classifiers.</p>
    <p class="project-meta">Ava Klissouras · Nicholas Place · Sampada Tumuluri<br>School of Data and Information Science, UNC–Chapel Hill</p>
    @if (data.state$ | async; as state) {
      @if (state.status === 'loading') { <p class="muted" role="status">Loading study data…</p> }
      @else if (state.status === 'error') { <div class="error" role="alert"><h2>Results unavailable</h2><p>The research data file could not be loaded. Refresh the page or regenerate <code>results.json</code>.</p></div> }
      @else {
        <section class="section"><p class="eyebrow">Research scope</p><h2>Research question and motivation</h2>
          <p class="section-intro">The research question is whether cough recordings contain acoustic information that can separate healthy participants from participants labeled COVID-19. The practical motivation is the cost, time, and transportation burden of conventional testing. Cough-based screening could eventually support low-barrier, mobile access, but this study evaluates classification performance only. It does not validate a diagnostic test.</p>
          <div class="grid"><div class="panel"><h3>Representation comparison</h3><p class="muted">Compare Wav2Vec2, a 768-dimensional speech representation, with HeAR, a 512-dimensional representation developed for health sounds such as coughs and breathing.</p></div>
          <div class="panel"><h3>Reproducible presentation</h3><p class="muted">Precompute embeddings and predictions, then present the methodology and results without requiring users to run the audio pipeline or have GPU access.</p></div></div>
        </section>
        <section class="section"><h2>Project Progression</h2>
          <p class="section-intro">The midway analysis applied logistic regression, k-nearest neighbors, and a linear SVM to both Wav2Vec2 and HeAR embeddings. Those simple models did not cleanly separate the classes. The linear SVM predicted only the healthy majority, although HeAR produced a higher ROC-AUC than Wav2Vec2. The final work continues the representation comparison using regularized logistic regression, a nonlinear RBF-SVM, and a Keras multilayer perceptron under one shared evaluation design.</p>
          <p class="scope-note"><strong>Final application scope.</strong> This site presents precomputed final-model results and interactive visualizations. It does not generate embeddings, play participant recordings, accept uploaded audio, or make live predictions.</p>
        </section>
        <section class="section" aria-labelledby="cohort"><p class="eyebrow">Data</p><h2 id="cohort">CoughVID cohort</h2>
          <p class="section-intro">CoughVID is a crowdsourced cough-recording dataset with participant metadata. We retained known healthy and COVID-19 labels, then required the dataset's cough detector confidence to be at least {{ state.data.cohort.quality_threshold }}. This removes likely non-cough audio; it does not verify diagnosis or recording quality.</p>
          <div class="grid"><div class="panel"><p class="eyebrow">Known-label cohort</p><p class="stat">{{ state.data.cohort.full.total.toLocaleString() }}</p><p class="muted">{{ state.data.cohort.full.healthy.toLocaleString() }} healthy · {{ state.data.cohort.full.covid.toLocaleString() }} COVID-19</p></div>
          <div class="panel"><p class="eyebrow">After quality filter</p><p class="stat">{{ state.data.cohort.filtered.total.toLocaleString() }}</p><p class="muted">{{ state.data.cohort.filtered.healthy.toLocaleString() }} healthy · {{ state.data.cohort.filtered.covid.toLocaleString() }} COVID-19. The minority class is {{ (100 * state.data.cohort.filtered.covid / state.data.cohort.filtered.total).toFixed(1) }}%.</p></div></div>
        </section>
        <section class="section"><p class="eyebrow">Final pipeline</p><h2>HeAR and Wav2Vec2 embeddings</h2><p class="section-intro">HeAR converts each recording into a 512-dimensional health-acoustic vector; Wav2Vec2 produces a 768-dimensional speech-oriented vector. Each classifier is fitted separately to both representations using the same filtered recordings, split indices, model settings, and evaluation metrics.</p>
          <ol class="pipeline"><li><span>01</span>CoughVID audio</li><li><span>02</span>Known labels</li><li><span>03</span>Quality ≥ {{ state.data.cohort.quality_threshold }}</li><li><span>04</span>Two embeddings</li><li><span>05</span>Three classifiers</li></ol>
        </section>
        <section class="section"><p class="eyebrow">Evaluation design</p><h2>Shared stratified split</h2><p class="section-intro">The final experiment uses a stratified 70/15/15 split so training, model decisions, and final evaluation use separate data. Models are fitted on 70% of the recordings, while 15% is used to select each decision threshold based on macro-F1. The remaining 15% is kept untouched until final evaluation, reducing the risk of overly optimistic results from tuning and testing on the same recordings. Stratification preserves the healthy and COVID-19 proportions in every split. The preliminary 80/20 split was sufficient for baseline exploration but did not provide this three-way separation.</p>
          <div class="table-wrap"><table><thead><tr><th>Split</th><th>Healthy</th><th>COVID-19</th><th>Total</th></tr></thead><tbody>
            @for (item of [['Train', state.data.cohort.splits.train], ['Validation', state.data.cohort.splits.validation], ['Test', state.data.cohort.splits.test]]; track item[0]) {
              <tr><td>{{ item[0] }}</td><td>{{ $any(item[1]).healthy }}</td><td>{{ $any(item[1]).covid }}</td><td>{{ $any(item[1]).healthy + $any(item[1]).covid }}</td></tr>
            }
          </tbody></table></div>
        </section>
      }
    }
  </article>`
})
export class AboutPage { protected readonly data = inject(ResearchDataService); }
