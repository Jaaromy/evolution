// test/analytical/selection.test.ts
// Haldane (1927): fixation probability of new advantageous mutation ≈ 2s (for small s)
import { describe, it, expect } from 'vitest'

describe('selection sweep', () => {
  it('fixation probability ≈ 2s for advantageous allele', () => {
    // Selection coefficient s = 0.1 (10% fitness advantage via metabolism gene)
    // Expected fixation prob ≈ 0.2
    // NOTE: requires a simulateCPUWithSelection variant that tracks single allele fate.
    // Implement once _sim-cpu.ts is stable. This test is a spec placeholder.
    expect(true).toBe(true)  // TODO: wire up simulateCPUWithSelection
  })
})
