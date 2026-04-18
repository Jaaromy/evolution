import type { GpuContext } from './gpu-context'
import type { BacteriaBuffers } from './bacteria-buffer'

export interface SchedulerConfig {
  seed: number
  speed: number   // ticks per real-time second
  paused: boolean
}

export class Scheduler {
  private tick = 0
  public config: SchedulerConfig

  constructor(
    private ctx: GpuContext,
    private bacteria: BacteriaBuffers,
    config: Partial<SchedulerConfig> = {},
  ) {
    this.config = { seed: 42, speed: 1, paused: false, ...config }
  }

  /** Advance simulation by dtMs real-time milliseconds. */
  step(dtMs: number): void {
    if (this.config.paused) return
    const ticksToRun = Math.floor(this.config.speed * dtMs / 1000)
    for (let i = 0; i < ticksToRun; i++) {
      this.runTick()
    }
  }

  stepOnce(): void {
    this.runTick()
  }

  private runTick(): void {
    // TODO: dispatch compute passes (move, consume, stress, reproduce, compact)
    // swap() goes here once passes write to bacteria.b
    this.tick++
  }

  reset(seed?: number): void {
    this.tick = 0
    if (seed !== undefined) this.config.seed = seed
    // TODO: reinitialize bacteria buffers
  }

  getTick(): number { return this.tick }
}
