// Hardy-Weinberg: in infinite pop, no selection, no mutation, random mating
// allele frequency p stays constant. For drift (finite pop N):
// Var(Δp) per generation ≈ p(1-p) / (2N)
import { describe, it, expect } from 'vitest'
import { simulateCPU } from './_sim-cpu'

describe('Hardy-Weinberg: allele freq stability under neutrality', () => {
  it('allele freq drift is within Wright-Fisher expected variance', () => {
    const N = 1000
    const generations = 200
    const { finalFreq, initialFreq } = simulateCPU({
      N, generations, mutationRate: 0, stressorLevel: 0, seed: 42,
    })

    const drift = Math.abs(finalFreq - initialFreq)
    const expectedStd = Math.sqrt(generations * initialFreq * (1 - initialFreq) / (2 * N))
    // 5σ bound — should comfortably pass
    expect(drift).toBeLessThan(5 * expectedStd)
  })
})
