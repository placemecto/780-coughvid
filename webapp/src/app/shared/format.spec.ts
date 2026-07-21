import { configValue, metric } from './format';

describe('research formatting', () => {
  it('formats metrics consistently to three decimals', () => expect(metric(0.660637)).toBe('0.661'));
  it('formats configurations for human reading', () => {
    expect(configValue([128, 32])).toBe('128 → 32');
    expect(configValue('class_weight')).toBe('class weight');
  });
});
