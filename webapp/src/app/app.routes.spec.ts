import { routes } from './app.routes';

describe('routes', () => {
  it('defines all five direct routes and safe redirects', () => {
    expect(routes.map(route => route.path)).toEqual(['', 'about', 'logistic-regression', 'svm', 'mlp', 'summary', '**']);
    expect(routes[0].redirectTo).toBe('about');
    expect(routes.at(-1)?.redirectTo).toBe('about');
  });
});
