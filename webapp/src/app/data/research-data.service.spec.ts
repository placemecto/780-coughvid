import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { firstValueFrom } from 'rxjs';
import { ResearchDataService } from './research-data.service';

describe('ResearchDataService', () => {
  beforeEach(() => TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] }));
  afterEach(() => TestBed.inject(HttpTestingController).verify());
  it('loads the exported JSON once', async () => {
    const service = TestBed.inject(ResearchDataService); const promise = firstValueFrom(service.results$);
    const request = TestBed.inject(HttpTestingController).expectOne('data/results.json');
    request.flush({ schema_version: 1, models: {} });
    expect((await promise).schema_version).toBe(1);
  });
  it('exposes an error state when loading fails', async () => {
    const service = TestBed.inject(ResearchDataService);
    const states: string[] = []; const done = new Promise<void>(resolve => service.state$.subscribe(state => { states.push(state.status); if (state.status === 'error') resolve(); }));
    TestBed.inject(HttpTestingController).expectOne('data/results.json').flush('missing', { status: 404, statusText: 'Not found' });
    await done; expect(states).toEqual(['loading', 'error']);
  });
});
