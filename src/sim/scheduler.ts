import type { GpuContext } from './gpu-context'
import type { BacteriaBuffers } from './bacteria-buffer'
import {
  BACTERIA_STRIDE_BYTES, MAX_BACTERIA, MAX_BIRTHS_PER_TICK,
  INITIAL_BACTERIA_COUNT, MS_PER_SECOND, STATS_INTERVAL_TICKS,
  PHYLOGENY_INTERVAL_TICKS, SIM_WIDTH, SIM_HEIGHT,
  FOOD_INITIAL_PER_CELL, FOOD_DIFFUSE_ALPHA, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS,
} from './constants'
import { seedBacteria } from './seed'
import { MovePass } from './passes/move-pass'
import { ConsumePass } from './passes/consume-pass'
import { StressPass } from './passes/stress-pass'
import { ReproducePass } from './passes/reproduce-pass'
import { CompactPass } from './passes/compact-pass'
import { FoodDiffusePass } from './passes/food-diffuse-pass'
import { PipettePass } from './passes/pipette'
import { StatsCollector } from './stats'
import { PhylogenyTracker } from './phylogeny'
import { useSimStore } from '../state/store'

export interface SchedulerConfig {
  seed: number
  speed: number
  paused: boolean
  stressor: number
  mutationRate: number
}

const BIRTH_EVENT_BYTES = MAX_BIRTHS_PER_TICK * 6 * 4
const FOOD_GRID_SIZE    = SIM_WIDTH * SIM_HEIGHT * 4  // bytes (u32 per cell)
const ALPHA_SCALED      = Math.round(FOOD_DIFFUSE_ALPHA * 1024)

export class Scheduler {
  private tick  = 0
  private count = 0
  public config: SchedulerConfig

  private baseUniformsBuf!:        GPUBuffer
  private stressUniformsBuf!:      GPUBuffer
  private reproduceUniformsBuf!:   GPUBuffer
  private compactUniformsBuf!:     GPUBuffer
  private foodDiffuseUniformsBuf!: GPUBuffer
  private counterBuf!:             GPUBuffer
  private countStaging!:           GPUBuffer
  private birthCountStaging!:      GPUBuffer
  private birthEventsBuf!:         GPUBuffer
  private birthEventsStaging!:     GPUBuffer
  private foodBufA!:               GPUBuffer
  private foodBufB!:               GPUBuffer

  private movePass      = new MovePass()
  private consumePass   = new ConsumePass()
  private stressPass    = new StressPass()
  private reproducePass = new ReproducePass()
  private compactPass   = new CompactPass()
  private diffusePass   = new FoodDiffusePass()
  private pipettePass   = new PipettePass()
  private stats!:       StatsCollector
  private phylogeny     = new PhylogenyTracker({ maxLeaves: 64 })

  private stepPending = false
  private tickAccum   = 0

  constructor(
    private ctx: GpuContext,
    private bacteria: BacteriaBuffers,
    config: Partial<SchedulerConfig> = {},
  ) {
    this.config = {
      seed: 42, speed: 1, paused: false, stressor: 0, mutationRate: 0.001,
      ...config,
    }
  }

  async init(initialCount = INITIAL_BACTERIA_COUNT): Promise<void> {
    const device = this.ctx.device
    this.count = initialCount

    this.baseUniformsBuf = device.createBuffer({
      size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.stressUniformsBuf = device.createBuffer({
      size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.reproduceUniformsBuf = device.createBuffer({
      size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.compactUniformsBuf = device.createBuffer({
      size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.foodDiffuseUniformsBuf = device.createBuffer({
      size: 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(
      this.foodDiffuseUniformsBuf, 0, new Uint32Array([ALPHA_SCALED]),
    )
    this.counterBuf = device.createBuffer({
      size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    })
    this.countStaging = device.createBuffer({
      size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.birthCountStaging = device.createBuffer({
      size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    this.birthEventsBuf = device.createBuffer({
      size: BIRTH_EVENT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    })
    this.birthEventsStaging = device.createBuffer({
      size: BIRTH_EVENT_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })

    const foodUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    this.foodBufA = device.createBuffer({ size: FOOD_GRID_SIZE, usage: foodUsage })
    this.foodBufB = device.createBuffer({ size: FOOD_GRID_SIZE, usage: foodUsage })
    this._initFoodGrid(device, this.foodBufA)

    this.stats = new StatsCollector(device, this.bacteria.read)

    await Promise.all([
      this.movePass.init(device),
      this.consumePass.init(device),
      this.stressPass.init(device),
      this.reproducePass.init(device),
      this.compactPass.init(device),
      this.diffusePass.init(device),
      this.pipettePass.init(device),
    ])
  }

  private _initFoodGrid(device: GPUDevice, buf: GPUBuffer): void {
    const data   = new Uint32Array(SIM_WIDTH * SIM_HEIGHT)
    const DISH_R2 = DISH_RADIUS * DISH_RADIUS
    for (let y = 0; y < SIM_HEIGHT; y++) {
      for (let x = 0; x < SIM_WIDTH; x++) {
        const dx = x - DISH_CENTER_X, dy = y - DISH_CENTER_Y
        if (dx*dx + dy*dy <= DISH_R2) data[y * SIM_WIDTH + x] = FOOD_INITIAL_PER_CELL
      }
    }
    device.queue.writeBuffer(buf, 0, data)
  }

  addFood(cx: number, cy: number, radius: number, amountRaw: number): void {
    const enc = this.ctx.device.createCommandEncoder()
    this.pipettePass.run(enc, this.foodBufA, cx, cy, radius, amountRaw)
    this.ctx.device.queue.submit([enc.finish()])
  }

  step(dtMs: number): void {
    if (this.config.paused || this.stepPending || this.count === 0) return
    this.tickAccum += this.config.speed * dtMs / MS_PER_SECOND
    const ticksToRun = Math.floor(this.tickAccum)
    if (ticksToRun === 0) return
    this.tickAccum -= ticksToRun
    this.stepPending = true
    this.runTicksAsync(ticksToRun).finally(() => { this.stepPending = false })
  }

  private async runTicksAsync(n: number): Promise<void> {
    for (let i = 0; i < n; i++) await this.runTick()
  }

  private async runTick(): Promise<void> {
    const device = this.ctx.device
    const { seed, stressor, mutationRate } = this.config
    const count = this.count

    device.queue.writeBuffer(this.baseUniformsBuf, 0,
      new Uint32Array([seed, this.tick, count, 0]))

    const stressBuf = new ArrayBuffer(32)
    const stressU32 = new Uint32Array(stressBuf)
    const stressF32 = new Float32Array(stressBuf)
    stressU32[0] = seed; stressU32[1] = this.tick; stressU32[2] = count; stressU32[3] = 0
    stressF32[4] = stressor
    device.queue.writeBuffer(this.stressUniformsBuf, 0, stressBuf)

    const repBuf = new ArrayBuffer(32)
    const repU32 = new Uint32Array(repBuf)
    const repF32 = new Float32Array(repBuf)
    repU32[0] = seed; repU32[1] = this.tick; repU32[2] = count; repU32[3] = count
    repF32[4] = mutationRate
    device.queue.writeBuffer(this.reproduceUniformsBuf, 0, repBuf)

    const compactCount = count + MAX_BIRTHS_PER_TICK
    device.queue.writeBuffer(this.compactUniformsBuf, 0,
      new Uint32Array([seed, this.tick, compactCount, 0]))

    device.queue.writeBuffer(this.counterBuf, 0, new Uint32Array([count]))

    const enc = device.createCommandEncoder()
    enc.clearBuffer(this.birthEventsBuf)

    // 1. Diffuse food A→B
    this.diffusePass.run(enc, this.foodBufA, this.foodBufB, this.foodDiffuseUniformsBuf)
    // 2. Move bacteria
    this.movePass.run(enc, this.bacteria.a, this.bacteria.b, this.baseUniformsBuf, count)
    // 3. Consume food from B (atomic)
    this.consumePass.run(enc, this.bacteria.b, this.bacteria.a, this.baseUniformsBuf, this.foodBufB, count)

    enc.clearBuffer(this.bacteria.a, count * BACTERIA_STRIDE_BYTES, MAX_BIRTHS_PER_TICK * BACTERIA_STRIDE_BYTES)

    this.stressPass.run(enc, this.bacteria.a, this.bacteria.b, this.stressUniformsBuf, count)
    this.reproducePass.run(enc, this.bacteria.b, this.bacteria.a, this.reproduceUniformsBuf, this.counterBuf, this.birthEventsBuf, count)

    enc.copyBufferToBuffer(this.counterBuf, 0, this.birthCountStaging, 0, 4)

    enc.clearBuffer(this.counterBuf)
    this.compactPass.run(enc, this.bacteria.a, this.bacteria.b, this.compactUniformsBuf, this.counterBuf, compactCount)

    enc.copyBufferToBuffer(this.counterBuf, 0, this.countStaging, 0, 4)
    enc.copyBufferToBuffer(this.birthEventsBuf, 0, this.birthEventsStaging, 0, BIRTH_EVENT_BYTES)

    device.queue.submit([enc.finish()])

    await Promise.all([
      this.countStaging.mapAsync(GPUMapMode.READ),
      this.birthCountStaging.mapAsync(GPUMapMode.READ),
      this.birthEventsStaging.mapAsync(GPUMapMode.READ),
    ])

    const newCount      = new Uint32Array(this.countStaging.getMappedRange())[0]
    const birthCountRaw = new Uint32Array(this.birthCountStaging.getMappedRange())[0]
    const childCount    = Math.min(Math.max(0, birthCountRaw - count), MAX_BIRTHS_PER_TICK)

    if (childCount > 0) {
      const raw = this.birthEventsStaging.getMappedRange(0, childCount * 6 * 4)
      this.phylogeny.addBirthBatch(new Uint32Array(raw.slice(0)), childCount, this.tick)
    }

    this.countStaging.unmap()
    this.birthCountStaging.unmap()
    this.birthEventsStaging.unmap()

    this.count = newCount
    this.bacteria.swap()
    // Swap food buffers: B (consumed) becomes new A for next diffuse
    ;[this.foodBufA, this.foodBufB] = [this.foodBufB, this.foodBufA]
    this.tick++

    if (this.count === 0) {
      const prev = useSimStore.getState().stats
      useSimStore.getState().setStats({ ...(prev ?? {
        tick: this.tick,
        traitHistograms: { speed: [], resistance: [], metabolism: [] },
        diversityIndex: 0,
        dominantGenomeHash: 0,
      }), tick: this.tick, populationCount: 0 })
    } else if (this.tick % STATS_INTERVAL_TICKS === 0) {
      this.stats
        .requestSnapshot(this.tick, this.bacteria.a, this.count)
        .then(s => useSimStore.getState().setStats(s))
        .catch(() => {})
    }
    if (this.tick % PHYLOGENY_INTERVAL_TICKS === 0 && this.count > 0) {
      useSimStore.getState().setPhylogeny(this.phylogeny.getTree())
    }
  }

  reset(seed?: number): void {
    if (this.stepPending) return
    if (seed !== undefined) this.config.seed = seed
    this.tick      = 0
    this.count     = INITIAL_BACTERIA_COUNT
    this.tickAccum = 0
    this.phylogeny = new PhylogenyTracker({ maxLeaves: 64 })
    seedBacteria(this.ctx.device, this.bacteria.a, INITIAL_BACTERIA_COUNT, this.config.seed)
    this._initFoodGrid(this.ctx.device, this.foodBufA)
  }

  getTick():  number { return this.tick }
  getCount(): number { return this.count }
  get foodBuf(): GPUBuffer { return this.foodBufA }
}
