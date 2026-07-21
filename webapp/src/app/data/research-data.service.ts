import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, catchError, map, of, shareReplay, startWith } from 'rxjs';
import { ResearchData } from './research-data';

@Injectable({ providedIn: 'root' })
export class ResearchDataService {
  private readonly http = inject(HttpClient);
  readonly results$: Observable<ResearchData> = this.http
    .get<ResearchData>('data/results.json')
    .pipe(shareReplay({ bufferSize: 1, refCount: false }));
  readonly state$ = this.results$.pipe(
    map(data => ({ status: 'ready' as const, data })),
    startWith({ status: 'loading' as const }),
    catchError(() => of({ status: 'error' as const })),
    shareReplay({ bufferSize: 1, refCount: false }),
  );
}
