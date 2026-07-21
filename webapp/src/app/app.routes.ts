import { Routes } from '@angular/router';
import { AboutPage } from './pages/about-page';
import { ModelPage } from './pages/model-page';
import { SummaryPage } from './pages/summary-page';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'about' },
  { path: 'about', component: AboutPage, title: 'About — Cough classification' },
  { path: 'logistic-regression', component: ModelPage, data: { model: 'logistic_regression' }, title: 'Logistic regression' },
  { path: 'svm', component: ModelPage, data: { model: 'svm' }, title: 'RBF-SVM' },
  { path: 'mlp', component: ModelPage, data: { model: 'mlp' }, title: 'Keras MLP' },
  { path: 'summary', component: SummaryPage, title: 'Model summary' },
  { path: '**', redirectTo: 'about' },
];
