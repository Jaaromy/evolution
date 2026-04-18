import { describe, it, expect } from 'vitest'
import { BACTERIA_STRIDE_F32, BACTERIA_STRIDE_BYTES, GENOME_WORDS } from '../../src/sim/constants'

describe('bacteria buffer layout', () => {
  it('stride is consistent', () => {
    expect(BACTERIA_STRIDE_BYTES).toBe(BACTERIA_STRIDE_F32 * 4)
  })

  it('BACTERIA_STRIDE_F32 is 22 (6 header fields + 16 genome words)', () => {
    expect(BACTERIA_STRIDE_F32).toBe(22)
  })

  it('GENOME_WORDS is 16', () => {
    expect(GENOME_WORDS).toBe(16)
  })
})
