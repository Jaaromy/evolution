import { movePass } from '../../src/sim/passes-ref/move'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { stressPass } from '../../src/sim/passes-ref/stress'
import { reproducePass } from '../../src/sim/passes-ref/reproduce'
import { compactPass } from '../../src/sim/passes-ref/compact'
import { BACTERIA_STRIDE_F32, FOOD_SCALE, FOOD_INITIAL_PER_CELL, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS } from '../../src/sim/constants'

interface SimParams {
  N: number
  generations: number
  mutationRate: number
  stressorLevel: number
  seed: number
}

export function simulateCPU(params: SimParams): { initialFreq: number; finalFreq: number } {
  const { generations, mutationRate, stressorLevel, seed } = params
  let N = params.N

  let buf = new Float32Array(N * BACTERIA_STRIDE_F32)
  for (let i = 0; i < N; i++) {
    const base = i * BACTERIA_STRIDE_F32
    buf[base + 0] = 512; buf[base + 1] = 512; buf[base + 2] = 300; buf[base + 3] = 1
    buf[base + 4]  = i
    buf[base + 6]  = 0x40000000
    buf[base + 16] = i < N / 2 ? 0x80000000 : 0
  }

  const initialFreq = countAlleleA(buf, N)

  const food = new Uint32Array(1024 * 1024)
  const DISH_R2 = DISH_RADIUS * DISH_RADIUS
  for (let y = 0; y < 1024; y++) {
    for (let x = 0; x < 1024; x++) {
      const dx = x - DISH_CENTER_X, dy = y - DISH_CENTER_Y
      if (dx*dx + dy*dy <= DISH_R2) food[y * 1024 + x] = FOOD_INITIAL_PER_CELL
    }
  }

  for (let gen = 0; gen < generations; gen++) {
    let nextId = N + gen * N * 2
    const newBuf = new Float32Array(N * 2 * BACTERIA_STRIDE_F32)
    let writeIdx = 0

    for (let i = 0; i < N; i++) {
      const bac = buf.slice(i * BACTERIA_STRIDE_F32, (i + 1) * BACTERIA_STRIDE_F32)
      const b  = movePass(bac, { seed, id: i, tick: gen })
      const b2 = consumePass(b, food, 0)  // no metabolic drain — food scarcity drives selection
      const b3 = stressPass(b2, stressorLevel, { seed, id: i, tick: gen })
      const [parent, child] = reproducePass(b3, { seed, id: i, tick: gen }, nextId++, 200, mutationRate)
      if (writeIdx < N * 2) { newBuf.set(parent, writeIdx * BACTERIA_STRIDE_F32); writeIdx++ }
      if (child && writeIdx < N * 2) { newBuf.set(child, writeIdx * BACTERIA_STRIDE_F32); writeIdx++ }
    }

    const { output, count } = compactPass(newBuf, writeIdx)
    buf = output
    N = count
    if (N === 0) break
  }

  return { initialFreq, finalFreq: countAlleleA(buf, N) }
}

function countAlleleA(buf: Float32Array, count: number): number {
  let a = 0
  for (let i = 0; i < count; i++) {
    const marker = buf[i * BACTERIA_STRIDE_F32 + 16]
    if (Math.min(marker, 0xFFFFFFFF) >>> 0 >= 0x80000000) a++
  }
  return count > 0 ? a / count : 0
}
