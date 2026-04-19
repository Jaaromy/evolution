// test/analytical/_sim-cpu.ts
import { movePass } from '../../src/sim/passes-ref/move'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { stressPass } from '../../src/sim/passes-ref/stress'
import { reproducePass } from '../../src/sim/passes-ref/reproduce'
import { compactPass } from '../../src/sim/passes-ref/compact'
import { BACTERIA_STRIDE_F32 } from '../../src/sim/constants'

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

  // Initialize N bacteria with ~50% allele A (top bit of GENE_SPEED at buf[6])
  let buf = new Float32Array(N * BACTERIA_STRIDE_F32)
  for (let i = 0; i < N; i++) {
    const base = i * BACTERIA_STRIDE_F32
    buf[base + 0] = 512; buf[base + 1] = 512; buf[base + 2] = 300; buf[base + 3] = 1
    buf[base + 4]  = i            // id
    buf[base + 6]  = 0x40000000  // GENE_SPEED — same for all, avoids food-scarcity selection
    buf[base + 16] = i < N / 2 ? 0x80000000 : 0  // neutral allele marker (genome word 10, unused by any decoder)
    buf[base + 22] = 1.0  // food_reserve — will be set from spatial grid each tick
  }

  const initialFreq = countAlleleA(buf, N)
  // Spatial food grid — scarcity from shared cells drives stochasticity
  const food = new Float32Array(1024 * 1024).fill(1.0)

  for (let gen = 0; gen < generations; gen++) {
    let nextId = N + gen * N * 2
    const newBuf = new Float32Array(N * 2 * BACTERIA_STRIDE_F32)
    let writeIdx = 0

    for (let i = 0; i < N; i++) {
      const bac = buf.slice(i * BACTERIA_STRIDE_F32, (i + 1) * BACTERIA_STRIDE_F32)
      let b = movePass(bac, { seed, id: i, tick: gen })
      const foodIdx = Math.max(0, Math.min(1024 * 1024 - 1, Math.floor(b[1]) * 1024 + Math.floor(b[0])))
      b[22] = food[foodIdx]  // load spatial food into slot 22 before consume
      const b2 = consumePass(b, 0)  // no metabolic drain — food scarcity drives selection
      food[foodIdx] = b2[22]  // write back depleted food to spatial grid
      const b3 = stressPass(b2, stressorLevel, { seed, id: i, tick: gen })
      const [parent, child] = reproducePass(b3, { seed, id: i, tick: gen }, nextId++, 200, mutationRate)
      if (writeIdx < N * 2) {
        newBuf.set(parent, writeIdx * BACTERIA_STRIDE_F32); writeIdx++
      }
      if (child && writeIdx < N * 2) {
        newBuf.set(child, writeIdx * BACTERIA_STRIDE_F32); writeIdx++
      }
    }

    const { output, count } = compactPass(newBuf, writeIdx)
    buf = output
    N = count
    if (N === 0) break
  }

  const finalFreq = countAlleleA(buf, N)
  return { initialFreq, finalFreq }
}

function countAlleleA(buf: Float32Array, count: number): number {
  let a = 0
  for (let i = 0; i < count; i++) {
    const marker = buf[i * BACTERIA_STRIDE_F32 + 16]  // neutral locus at genome word 10
    if (Math.min(marker, 0xFFFFFFFF) >>> 0 >= 0x80000000) a++
  }
  return count > 0 ? a / count : 0
}
