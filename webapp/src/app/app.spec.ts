import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { App } from './app';

describe('App', () => {
  beforeEach(() => TestBed.configureTestingModule({ imports: [App], providers: [provideRouter([])] }));
  it('renders all five research navigation tabs', () => {
    const fixture = TestBed.createComponent(App); fixture.detectChanges();
    const labels = [...fixture.nativeElement.querySelectorAll('nav a')].map((node: Element) => node.textContent?.trim());
    expect(labels).toEqual(['About', 'Logistic Regression', 'SVM', 'MLP', 'Summary']);
  });
});
