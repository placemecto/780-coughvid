import { EmbeddingComparison, ModelResult } from '../data/research-data';
import { hasLearningCurves } from './model-page';

const result = { history: { epoch: [1] } } as unknown as ModelResult;
const comparison = { hear: result, wav2vec2: result } as EmbeddingComparison;
describe('MLP learning curves', () => {
  it('shows them only for an MLP with both embedding histories', () => {
    expect(hasLearningCurves('mlp', comparison)).toBe(true);
    expect(hasLearningCurves('svm', comparison)).toBe(false);
    expect(hasLearningCurves('mlp', { ...comparison, wav2vec2: { ...result, history: null } })).toBe(false);
  });
});
