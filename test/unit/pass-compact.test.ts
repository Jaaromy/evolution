import { describe, it, expect } from 'vitest'
import { compactPass } from '../../src/sim/passes-ref/compact'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'

function makeBuf(aliveFlags: number[]): Float32Array {
  const buf = new Float32Array(aliveFlags.length * BACTERIA_STRIDE_F32)
  aliveFlags.forEach((alive, i) => {
    buf[i * BACTERIA_STRIDE_F32 + 3] = alive
    buf[i * BACTERIA_STRIDE_F32 + 4] = i  // id = index for tracking
  })
  return buf
}

describe('compactPass', () => {
  it('removes dead entries, preserves alive in order', () => {
    const input = makeBuf([1, 0, 1, 0, 1])
    const { output, count } = compactPass(input, 5)
    expect(count).toBe(3)
    // All 3 alive slots should have alive=1
    for (let i = 0; i < 3; i++) {
      expect(output[i * BACTERIA_STRIDE_F32 + 3]).toBe(1)
    }
  })

  it('empty input → count 0', () => {
    const { count } = compactPass(new Float32Array(0), 0)
    expect(count).toBe(0)
  })

  it('all dead → count 0', () => {
    const { count } = compactPass(makeBuf([0, 0, 0]), 3)
    expect(count).toBe(0)
  })

  it('all alive → count = N', () => {
    const { count } = compactPass(makeBuf([1, 1, 1, 1]), 4)
    expect(count).toBe(4)
  })

  it('preserves all fields of alive bacteria', () => {
    const input = makeBuf([0, 1, 0])
    input[1 * BACTERIA_STRIDE_F32 + 0] = 123.45  // pos.x
    const { output, count } = compactPass(input, 3)
    expect(count).toBe(1)
    expect(output[0]).toBeCloseTo(123.45)  // pos.x preserved
  })
})
