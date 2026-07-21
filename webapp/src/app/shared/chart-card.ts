import { ChangeDetectionStrategy, Component, input } from '@angular/core';
import { EChartsOption } from 'echarts';
import { NgxEchartsDirective } from 'ngx-echarts';

@Component({
  selector: 'app-chart-card', imports: [NgxEchartsDirective], changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <section class="chart-card" [attr.aria-label]="title()">
      <div class="heading"><p>{{ kicker() }}</p><h3>{{ title() }}</h3></div>
      <div echarts [options]="options()" [initOpts]="{ renderer: 'svg' }" class="chart" role="img" [attr.aria-label]="description()"></div>
      <p class="interpretation"><strong>Interpretation.</strong> {{ interpretation() }}</p>
    </section>
  `,
  styles: [`
    .chart-card { background:#080808; padding:clamp(1rem,2.5vw,1.75rem); min-width:0; }
    .heading p { color:#777; text-transform:uppercase; letter-spacing:.12em; font-size:.7rem; margin:0 0 .45rem; }
    h3 { font-size:1.15rem; }
    .chart { height:340px; width:100%; }
    .interpretation { border-top:1px solid #292929; padding-top:1rem; color:#aaa; line-height:1.55; margin:0; min-height:5.6rem; }
    .interpretation strong { color:#eee; }
    @media(max-width:480px){ .chart{height:290px;} }
  `]
})
export class ChartCard {
  readonly title = input.required<string>(); readonly kicker = input('Result view');
  readonly options = input.required<EChartsOption>(); readonly description = input.required<string>();
  readonly interpretation = input.required<string>();
}
