import { BACTERIA_STRIDE_F32, BACTERIA_STRIDE_BYTES, U32_MAX, GENOME_HASH_MULTIPLIER, GENOME_WORDS } from './constants'

const SAMPLE_SIZE  = 64
const HIST_BUCKETS = 16

export interface SimStats {
  tick: number
  populationCount: number
  traitHistograms: {
    speed:      number[]
    resistance: number[]
    metabolism: number[]
  }
  diversityIndex:     number
  dominantGenomeHash: number
}

export class StatsCollector {
  constructor(private device: GPUDevice, private readBuf: GPUBuffer) {}

  async requestSnapshot(tick: number, srcBuf: GPUBuffer, populationCount: number): Promise<SimStats> {
    const sampleN  = Math.min(SAMPLE_SIZE, populationCount)
    const copySize = sampleN * BACTERIA_STRIDE_BYTES

    const enc = this.device.createCommandEncoder()
    enc.copyBufferToBuffer(srcBuf, 0, this.readBuf, 0, copySize)
    this.device.queue.submit([enc.finish()])

    await this.readBuf.mapAsync(GPUMapMode.READ, 0, copySize)
    const mapped = this.readBuf.getMappedRange(0, copySize)
    const view   = new Float32Array(mapped)
    const u32    = new Uint32Array(mapped)

    const speedHist      = new Array<number>(HIST_BUCKETS).fill(0)
    const resistanceHist = new Array<number>(HIST_BUCKETS).fill(0)
    const metabolismHist = new Array<number>(HIST_BUCKETS).fill(0)
    let alive = 0
    const genomeCounts = new Map<number, number>()

    for (let i = 0; i < sampleN; i++) {
      const base = i * BACTERIA_STRIDE_F32
      if (view[base + 3] === 0) continue
      alive++
      const speed      = Math.min(view[base + 6], U32_MAX) >>> 0
      const resistance = Math.min(view[base + 7], U32_MAX) >>> 0
      const metabolism = Math.min(view[base + 8], U32_MAX) >>> 0
      speedHist[Math.floor(speed      / 0x100000000 * HIST_BUCKETS)]++
      resistanceHist[Math.floor(resistance / 0x100000000 * HIST_BUCKETS)]++
      metabolismHist[Math.floor(metabolism / 0x100000000 * HIST_BUCKETS)]++

      let h = 0
      for (let w = 6; w < 6 + GENOME_WORDS; w++) h = (Math.imul(h ^ u32[base + w], GENOME_HASH_MULTIPLIER)) >>> 0
      genomeCounts.set(h, (genomeCounts.get(h) ?? 0) + 1)
    }

    this.readBuf.unmap()

    const diversity = alive > 0
      ? 1 - resistanceHist.reduce((s, v) => s + (v / alive) ** 2, 0)
      : 0

    let dominantGenomeHash = 0
    let maxCount = 0
    for (const [hash, count] of genomeCounts) {
      if (count > maxCount) { maxCount = count; dominantGenomeHash = hash }
    }

    return {
      tick,
      populationCount,
      traitHistograms: { speed: speedHist, resistance: resistanceHist, metabolism: metabolismHist },
      diversityIndex: diversity,
      dominantGenomeHash,
    }
  }
}
