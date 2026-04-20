import { describe, it, expect } from 'vitest'
import { simulateCPU } from '../analytical/_sim-cpu'

const SEED = 0xDEADBEEF
const N = 200
const GENS = 100

describe('golden regression', () => {
  it('matches known output for seed=0xDEADBEEF, N=200, gens=100', () => {
    const { finalFreq } = simulateCPU({
      N, generations: GENS, mutationRate: 0, stressorLevel: 0, seed: SEED,
    })
    // DO NOT update this value to make the test pass — investigate divergence instead.
    expect(finalFreq).toBeCloseTo(0.5259615384615385, 4)
  })
})
