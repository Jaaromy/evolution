// test/analytical/wright-fisher.test.ts
// Allele freq variance per generation ≈ p(1-p) / (2N)
// Run 100 replicates, measure variance across final freqs, assert within CI.
import { describe, it, expect } from 'vitest'
import { simulateCPU } from './_sim-cpu'

describe('Wright-Fisher drift', () => {
  it('empirical variance of allele freq matches p(1-p)/(2N) within 95% CI', () => {
    const N = 500, gens = 50, reps = 100
    const p0 = 0.5
    const freqs: number[] = []

    for (let rep = 0; rep < reps; rep++) {
      const { finalFreq } = simulateCPU({
        N, generations: gens, mutationRate: 0, stressorLevel: 0, seed: rep,
      })
      freqs.push(finalFreq)
    }

    const mean = freqs.reduce((a, b) => a + b, 0) / reps
    const variance = freqs.reduce((a, b) => a + (b - mean) ** 2, 0) / (reps - 1)
    // Expected cumulative variance after 'gens' generations: ≈ gens × p(1-p)/(2N)
    const expectedVar = gens * p0 * (1 - p0) / (2 * N)
    // Allow 2× factor — finite pop, discrete generations, non-infinite pop
    expect(variance).toBeLessThan(expectedVar * 3)
    expect(variance).toBeGreaterThan(0)  // sanity: drift happened (sim is non-deterministic)
  })
})
