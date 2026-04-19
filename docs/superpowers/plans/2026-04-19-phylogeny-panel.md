# Phylogeny Panel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire live birth events from the GPU reproduce pass into `PhylogenyTracker` and render a pruned, trait-coloured dendrogram in the Phylogeny panel.

**Architecture:** `reproduce.wgsl` writes 6 u32s per child (parentId, childId, 4 gene values) into a dedicated `birthEventsBuf`. The scheduler copies this buffer and the reproduce counter to staging before clearing the counter for compact, then reads all three staging buffers in parallel via `Promise.all`. Birth events feed a `PhylogenyTracker` (maxLeaves=64, mixed oldest/newest prune). Every 60 ticks the pruned tree is pushed to Zustand as a plain `Record<number, PhylogenyNode>`. `PhylogenyPanel` renders a canvas dendrogram with a trait-colour toggle.

**Tech Stack:** WebGPU (WGSL), TypeScript, Vitest (unit), Playwright (shader), React, Zustand

---

## File Map

| File | Action |
|------|--------|
| `src/sim/phylogeny.ts` | Full rewrite — `genes[4]`, `addBirthBatch`, mixed prune, serializable `getTree()` |
| `src/sim/passes/reproduce.wgsl` | Add binding 4 (`birth_events`), write 6 u32s per child after gene loop |
| `src/sim/passes/reproduce-pass.ts` | Add `birthEventsBuf` param to `run()` |
| `src/sim/scheduler.ts` | Add 3 new buffers, updated encoder sequence, tracker, `Promise.all`, `setPhylogeny` |
| `src/state/store.ts` | Add `phylogeny: Record<number, PhylogenyNode> | null` + `setPhylogeny` |
| `src/ui/PhylogenyPanel.tsx` | Replace placeholder with canvas dendrogram + trait `<select>` |
| `test/unit/phylogeny.test.ts` | Update schema (`genes` replaces `genomeHash`), add mixed-prune test |
| `test/shader/reproduce-pass.spec.ts` | Add `birthEventsBuf` binding 4 to both existing tests + add birth events verification test |

---

## Task 1: Update PhylogenyTracker

**Files:**
- Modify: `src/sim/phylogeny.ts`
- Modify: `test/unit/phylogeny.test.ts`

- [ ] **Step 1: Write updated + new failing tests**

Replace `test/unit/phylogeny.test.ts` entirely:

```typescript
import { describe, it, expect } from 'vitest'
import { PhylogenyTracker } from '../../src/sim/phylogeny'
import type { PhylogenyNode } from '../../src/sim/phylogeny'

describe('PhylogenyTracker', () => {
  it('records birth event and can retrieve parent', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 10, genes: [1, 2, 3, 4] })
    expect(tracker.getParent(1)).toBe(0)
  })

  it('prunes to maxLeaves when exceeded', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 4 })
    // 20 births triggers prune multiple times, converging to maxLeaves leaves
    for (let i = 1; i <= 20; i++) {
      tracker.addBirth({ parentId: 0, childId: i, tick: i, genes: [0, 0, 0, 0] })
    }
    expect(tracker.leafCount()).toBeLessThanOrEqual(4)
  })

  it('mixed prune retains both oldest and newest leaves', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 4 })
    // 20 births: after multiple prunes, tree stabilises with oldest [1,2] and newest [19,20]
    for (let i = 1; i <= 20; i++) {
      tracker.addBirth({ parentId: 0, childId: i, tick: i, genes: [0, 0, 0, 0] })
    }
    const tree = tracker.getTree()
    // Oldest 2 leaves (tick 1 and 2) retained by mixed prune
    expect(tree[1]).toBeDefined()
    expect(tree[2]).toBeDefined()
    // Newest 2 leaves (tick 19 and 20) retained by mixed prune
    expect(tree[19]).toBeDefined()
    expect(tree[20]).toBeDefined()
  })

  it('lineage depth is correct', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 1, genes: [0, 0, 0, 0] })
    tracker.addBirth({ parentId: 1, childId: 2, tick: 2, genes: [0, 0, 0, 0] })
    tracker.addBirth({ parentId: 2, childId: 3, tick: 3, genes: [0, 0, 0, 0] })
    expect(tracker.depth(3)).toBe(3)
  })

  it('addBirthBatch adds multiple births from flat Uint32Array', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    // Two events: (parentId=0, childId=1, genes=[10,20,30,40]) and (parentId=1, childId=2, genes=[50,60,70,80])
    const data = new Uint32Array([
      0, 1, 10, 20, 30, 40,
      1, 2, 50, 60, 70, 80,
    ])
    tracker.addBirthBatch(data, 2, 5)
    expect(tracker.getParent(1)).toBe(0)
    expect(tracker.getParent(2)).toBe(1)
    const tree = tracker.getTree()
    expect(tree[1].genes).toEqual([10, 20, 30, 40])
    expect(tree[2].genes).toEqual([50, 60, 70, 80])
    expect(tree[1].tick).toBe(5)
  })

  it('getTree returns a plain object (serializable)', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 1, genes: [1, 2, 3, 4] })
    const tree = tracker.getTree()
    expect(tree.constructor).toBe(Object)
    expect(JSON.parse(JSON.stringify(tree))).toBeTruthy()
  })
})
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
npm run test:unit -- phylogeny
```

Expected: multiple failures (wrong type signatures, missing methods)

- [ ] **Step 3: Replace `src/sim/phylogeny.ts`**

```typescript
interface BirthEvent {
  parentId: number
  childId: number
  tick: number
  genes: [number, number, number, number]
}

export interface PhylogenyNode {
  id: number
  parentId: number
  tick: number
  genes: [number, number, number, number]
  children: number[]
}

export class PhylogenyTracker {
  private nodes = new Map<number, PhylogenyNode>()
  private maxLeaves: number

  constructor(opts: { maxLeaves: number }) {
    this.maxLeaves = opts.maxLeaves
    this.nodes.set(0, { id: 0, parentId: -1, tick: 0, genes: [0, 0, 0, 0], children: [] })
  }

  addBirth(event: BirthEvent): void {
    const parent = this.nodes.get(event.parentId)
    if (parent) parent.children.push(event.childId)
    this.nodes.set(event.childId, {
      id: event.childId,
      parentId: event.parentId,
      tick: event.tick,
      genes: event.genes,
      children: [],
    })
    if (this.nodes.size > this.maxLeaves * 2) this.prune()
  }

  addBirthBatch(data: Uint32Array, count: number, tick: number): void {
    for (let i = 0; i < count; i++) {
      const base = i * 6
      this.addBirth({
        parentId: data[base],
        childId:  data[base + 1],
        tick,
        genes: [data[base + 2], data[base + 3], data[base + 4], data[base + 5]],
      })
    }
  }

  getParent(id: number): number | undefined {
    return this.nodes.get(id)?.parentId
  }

  leafCount(): number {
    let count = 0
    for (const node of this.nodes.values()) {
      if (node.children.length === 0) count++
    }
    return count
  }

  depth(id: number): number {
    let d = 0, cur = id
    while (this.nodes.get(cur)?.parentId !== -1 && this.nodes.get(cur) !== undefined) {
      cur = this.nodes.get(cur)!.parentId
      d++
      if (d > 10000) break
    }
    return d
  }

  private prune(): void {
    const leaves: number[] = []
    for (const [id, node] of this.nodes.entries()) {
      if (node.children.length === 0) leaves.push(id)
    }
    const half = Math.floor(this.maxLeaves / 2)
    const sorted = [...leaves].sort(
      (a, b) => (this.nodes.get(a)?.tick ?? 0) - (this.nodes.get(b)?.tick ?? 0)
    )
    const keepLeaves = new Set([
      ...sorted.slice(0, half),    // oldest half
      ...sorted.slice(-half),      // newest half
    ])
    const keep = new Set<number>()
    for (const id of keepLeaves) {
      let cur: number | undefined = id
      while (cur !== undefined && !keep.has(cur)) {
        keep.add(cur)
        cur = this.nodes.get(cur)?.parentId
        if (cur === -1) break
      }
    }
    for (const id of this.nodes.keys()) {
      if (!keep.has(id)) this.nodes.delete(id)
    }
  }

  getTree(): Record<number, PhylogenyNode> {
    return Object.fromEntries(this.nodes)
  }
}
```

- [ ] **Step 4: Run tests and confirm they pass**

```bash
npm run test:unit -- phylogeny
```

Expected: all 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/sim/phylogeny.ts test/unit/phylogeny.test.ts
git commit -m "feat: PhylogenyTracker — genes[4], addBirthBatch, mixed prune, serializable getTree"
```

---

## Task 2: Add birth events to reproduce.wgsl

**Files:**
- Modify: `src/sim/passes/reproduce.wgsl`
- Modify: `src/sim/passes/reproduce-pass.ts`
- Modify: `test/shader/reproduce-pass.spec.ts`

Adding binding 4 to the WGSL will break existing shader tests (auto layout now requires it). Fix the tests in the same commit.

- [ ] **Step 1: Run existing reproduce shader tests to establish baseline**

```bash
npm run test:shader -- --grep "reproduce pass"
```

Expected: 2 tests PASS (record current state before breaking them)

- [ ] **Step 2: Add binding 4 and birth event writes to `src/sim/passes/reproduce.wgsl`**

Add after `@group(0) @binding(3)` line:

```wgsl
@group(0) @binding(4) var<storage, read_write> birth_events: array<u32>;
```

Add after the closing brace of the `for (var g: ...)` gene mutation loop (at the very end of the `main` function, before the final `}`):

```wgsl
  let ebase = (slot - uniforms.count) * 6u;
  birth_events[ebase + 0u] = loadGene(bacteria_in[base + 4u]);   // parentId
  birth_events[ebase + 1u] = child_id;                            // childId
  birth_events[ebase + 2u] = loadGene(bacteria_out[cbase + 6u]); // speedGene (post-mutation)
  birth_events[ebase + 3u] = loadGene(bacteria_out[cbase + 7u]); // resistanceGene
  birth_events[ebase + 4u] = loadGene(bacteria_out[cbase + 8u]); // metabolismGene
  birth_events[ebase + 5u] = loadGene(bacteria_out[cbase + 9u]); // reproductionGene
```

The final `src/sim/passes/reproduce.wgsl` `main` function should end as:

```wgsl
  let rng           = rngForBacterium(uniforms.seed, i, uniforms.tick, 2u);
  let mut_threshold = u32(round(uniforms.mutation_rate * 4294967295.0));
  var rng_arr       = array<u32, 4>(rng.x, rng.y, rng.z, rng.w);

  for (var g: u32 = 0u; g < 16u; g++) {
    let gene     = loadGene(bacteria_in[base + 6u + g]);
    let rng_word = rng_arr[g % 4u];
    var new_gene = gene;
    if (rng_word < mut_threshold) { new_gene = gene ^ (rng_word * 0x9E3779B9u); }
    bacteria_out[cbase + 6u + g] = f32(new_gene);
  }

  let ebase = (slot - uniforms.count) * 6u;
  birth_events[ebase + 0u] = loadGene(bacteria_in[base + 4u]);
  birth_events[ebase + 1u] = child_id;
  birth_events[ebase + 2u] = loadGene(bacteria_out[cbase + 6u]);
  birth_events[ebase + 3u] = loadGene(bacteria_out[cbase + 7u]);
  birth_events[ebase + 4u] = loadGene(bacteria_out[cbase + 8u]);
  birth_events[ebase + 5u] = loadGene(bacteria_out[cbase + 9u]);
}
```

- [ ] **Step 3: Update `src/sim/passes/reproduce-pass.ts` to add binding 4**

Replace the `run()` method:

```typescript
  run(
    enc: GPUCommandEncoder,
    from: GPUBuffer,
    to: GPUBuffer,
    uniformsBuf: GPUBuffer,
    counterBuf: GPUBuffer,
    birthEventsBuf: GPUBuffer,
    count: number,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
        { binding: 3, resource: { buffer: counterBuf } },
        { binding: 4, resource: { buffer: birthEventsBuf } },
      ],
    })
    const pass = enc.beginComputePass()
    pass.setPipeline(this.pipeline!)
    pass.setBindGroup(0, bg)
    pass.dispatchWorkgroups(Math.ceil(count / 64))
    pass.end()
  }
```

- [ ] **Step 4: Update `test/shader/reproduce-pass.spec.ts` — add binding 4 to both existing tests and add a birth events verification test**

In the `page.evaluate` closure of the first test (`parent energy halved when threshold met`), add `birthEventsBuf` and binding 4:

```typescript
      // Add after counterBuf creation, before createShaderModule:
      const birthEventsBuf = device.createBuffer({
        size: 6 * 4,  // 1 event slot = 6 u32s
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
```

And add to the bind group entries array:
```typescript
          { binding: 4, resource: { buffer: birthEventsBuf } },
```

Do the same for the second test (`no reproduction when below threshold`).

Then add a new test at the bottom of the file:

```typescript
test('reproduce pass: birth events buffer populated on reproduction', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const SEED        = 10
  const TICK        = 1
  const NEXT_ID     = 1000
  const REPRO_GENE  = 0x40000000  // threshold ≈ 300
  const ENERGY      = 400.0
  const SPEED_GENE  = 0x12345678  // distinctive value

  const bacterium = makeBacterium({ energy: ENERGY, alive: 1, id: 42, reproGene: REPRO_GENE })
  bacterium[6] = SPEED_GENE  // gene slot 0 = speed

  const wgslSrc  = REPRODUCE_WGSL
  const bacArray = Array.from(bacterium)
  const unifBuf  = makeUniformsBuffer(SEED, TICK, 1, NEXT_ID, 0.0)  // mutation_rate=0: genes unchanged
  const unifArray = Array.from(new Uint8Array(unifBuf))

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, unifBytes]: [string, number[], number[]]) => {
      const STRIDE    = 23
      const MAX_SLOTS = 2

      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint8Array(unifBytes)
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize * MAX_SLOTS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const uniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const counterBuf = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(counterBuf, 0, new Uint32Array([1]))  // counter starts at count=1

      // Birth events buffer: 1 event = 6 u32s = 24 bytes
      const birthEventsBuf = device.createBuffer({
        size: 6 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      })
      const birthEventsRead = device.createBuffer({
        size: 6 * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      })

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: counterBuf } },
          { binding: 4, resource: { buffer: birthEventsBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(birthEventsBuf, 0, birthEventsRead, 0, 6 * 4)
      device.queue.submit([enc.finish()])

      await birthEventsRead.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Uint32Array(birthEventsRead.getMappedRange().slice(0)))
      birthEventsRead.unmap()
      return result
    },
    [wgslSrc, bacArray, unifArray] as [string, number[], number[]],
  )

  if (gpuResult === null) { test.skip(true, 'WebGPU not available'); return }

  // Event at index 0: [parentId=42, childId=NEXT_ID, speedGene=SPEED_GENE, ...]
  expect(gpuResult[0]).toBe(42)         // parentId = parent's id field
  expect(gpuResult[1]).toBe(NEXT_ID)    // childId = next_id + (slot - count) = 1000 + 0
  expect(gpuResult[2]).toBe(SPEED_GENE) // speedGene (mutation_rate=0 → unchanged)
})
```

- [ ] **Step 5: Run all reproduce shader tests**

```bash
npm run test:shader -- --grep "reproduce pass"
```

Expected: all 3 tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/sim/passes/reproduce.wgsl src/sim/passes/reproduce-pass.ts test/shader/reproduce-pass.spec.ts
git commit -m "feat: reproduce pass emits birth events (binding 4, 6 u32s per child)"
```

---

## Task 3: Update Zustand store

**Files:**
- Modify: `src/state/store.ts`

- [ ] **Step 1: Add `phylogeny` field and `setPhylogeny` action**

Replace `src/state/store.ts` entirely:

```typescript
import { create } from 'zustand'
import type { SimStats } from '../sim/stats'
import type { PhylogenyNode } from '../sim/phylogeny'

export interface SimParams {
  mutationRate: number
  stressorStrength: number
  seedInput: string
}

export interface EventEntry {
  tick: number
  type: 'stressor' | 'param_change' | 'capacity_full' | 'snapshot'
  detail: string
}

interface SimStore {
  paused: boolean
  speed: number
  tick: number
  params: SimParams
  events: EventEntry[]
  stats: SimStats | null
  phylogeny: Record<number, PhylogenyNode> | null

  setSpeed(s: number): void
  setPaused(p: boolean): void
  setParam<K extends keyof SimParams>(key: K, value: SimParams[K]): void
  addEvent(e: EventEntry): void
  setStats(s: SimStats): void
  setTick(t: number): void
  setPhylogeny(tree: Record<number, PhylogenyNode>): void
}

export const useSimStore = create<SimStore>((set) => ({
  paused: false,
  speed: 1,
  tick: 0,
  params: { mutationRate: 0.001, stressorStrength: 0, seedInput: '42' },
  events: [],
  stats: null,
  phylogeny: null,

  setSpeed:     (speed)   => set({ speed }),
  setPaused:    (paused)  => set({ paused }),
  setParam:     (key, value) => set((s) => ({ params: { ...s.params, [key]: value } })),
  addEvent:     (e) => set((s) => ({ events: [e, ...s.events].slice(0, 200) })),
  setStats:     (stats)   => set({ stats }),
  setTick:      (tick)    => set({ tick }),
  setPhylogeny: (phylogeny) => set({ phylogeny }),
}))
```

- [ ] **Step 2: Verify unit tests still pass**

```bash
npm run test:unit
```

Expected: all unit tests PASS

- [ ] **Step 3: Commit**

```bash
git add src/state/store.ts
git commit -m "feat: add phylogeny field to store"
```

---

## Task 4: Update Scheduler

**Files:**
- Modify: `src/sim/scheduler.ts`

- [ ] **Step 1: Replace `src/sim/scheduler.ts`**

```typescript
import type { GpuContext } from './gpu-context'
import type { BacteriaBuffers } from './bacteria-buffer'
import { BACTERIA_STRIDE_BYTES, MAX_BACTERIA, MAX_BIRTHS_PER_TICK, INITIAL_BACTERIA_COUNT, MS_PER_SECOND, STATS_INTERVAL_TICKS } from './constants'
import { seedBacteria } from './seed'
import { MovePass } from './passes/move-pass'
import { ConsumePass } from './passes/consume-pass'
import { StressPass } from './passes/stress-pass'
import { ReproducePass } from './passes/reproduce-pass'
import { CompactPass } from './passes/compact-pass'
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

const BIRTH_EVENT_BYTES = MAX_BIRTHS_PER_TICK * 6 * 4  // 24KB

export class Scheduler {
  private tick  = 0
  private count = 0
  public config: SchedulerConfig

  private baseUniformsBuf!:      GPUBuffer
  private stressUniformsBuf!:    GPUBuffer
  private reproduceUniformsBuf!: GPUBuffer
  private compactUniformsBuf!:   GPUBuffer
  private counterBuf!:           GPUBuffer
  private countStaging!:         GPUBuffer
  private birthCountStaging!:    GPUBuffer
  private birthEventsBuf!:       GPUBuffer
  private birthEventsStaging!:   GPUBuffer
  private foodBuf!:              GPUBuffer

  private movePass       = new MovePass()
  private consumePass    = new ConsumePass()
  private stressPass     = new StressPass()
  private reproducePass  = new ReproducePass()
  private compactPass    = new CompactPass()
  private stats!:        StatsCollector
  private phylogeny      = new PhylogenyTracker({ maxLeaves: 64 })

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
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    this.birthEventsStaging = device.createBuffer({
      size: BIRTH_EVENT_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })

    const foodData = new Float32Array(MAX_BACTERIA).fill(1.0)
    this.foodBuf = device.createBuffer({
      size: foodData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    device.queue.writeBuffer(this.foodBuf, 0, foodData)

    this.stats = new StatsCollector(device, this.bacteria.read)

    await Promise.all([
      this.movePass.init(device),
      this.consumePass.init(device),
      this.stressPass.init(device),
      this.reproducePass.init(device),
      this.compactPass.init(device),
    ])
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
    for (let i = 0; i < n; i++) {
      await this.runTick()
    }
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

    this.movePass.run(enc, this.bacteria.a, this.bacteria.b, this.baseUniformsBuf, count)
    this.consumePass.run(enc, this.bacteria.b, this.bacteria.a, this.baseUniformsBuf, count)

    enc.clearBuffer(this.bacteria.a, count * BACTERIA_STRIDE_BYTES, MAX_BIRTHS_PER_TICK * BACTERIA_STRIDE_BYTES)

    this.stressPass.run(enc, this.bacteria.a, this.bacteria.b, this.stressUniformsBuf, count)
    this.reproducePass.run(enc, this.bacteria.b, this.bacteria.a, this.reproduceUniformsBuf, this.counterBuf, this.birthEventsBuf, count)

    // Capture reproduce counter (= count + childCount) before clearing for compact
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

    const newCount        = new Uint32Array(this.countStaging.getMappedRange())[0]
    const birthCountRaw   = new Uint32Array(this.birthCountStaging.getMappedRange())[0]
    const childCount      = Math.min(Math.max(0, birthCountRaw - count), MAX_BIRTHS_PER_TICK)

    if (childCount > 0) {
      const raw = this.birthEventsStaging.getMappedRange(0, childCount * 6 * 4)
      this.phylogeny.addBirthBatch(new Uint32Array(raw.slice(0)), childCount, this.tick)
    }

    this.countStaging.unmap()
    this.birthCountStaging.unmap()
    this.birthEventsStaging.unmap()

    this.count = newCount
    this.bacteria.swap()
    this.tick++

    if (this.tick % STATS_INTERVAL_TICKS === 0 && this.count > 0) {
      this.stats
        .requestSnapshot(this.tick, this.bacteria.a, this.count)
        .then(s => useSimStore.getState().setStats(s))
        .catch(() => {})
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
  }

  getTick():  number { return this.tick }
  getCount(): number { return this.count }
}
```

- [ ] **Step 2: Run all unit tests**

```bash
npm run test:unit
```

Expected: all PASS (scheduler has no unit tests, but related unit tests should be unaffected)

- [ ] **Step 3: Commit**

```bash
git add src/sim/scheduler.ts
git commit -m "feat: scheduler wires birth events to PhylogenyTracker, pushes tree every 60 ticks"
```

---

## Task 5: Implement PhylogenyPanel

**Files:**
- Modify: `src/ui/PhylogenyPanel.tsx`

- [ ] **Step 1: Replace `src/ui/PhylogenyPanel.tsx`**

```typescript
import { useEffect, useRef, useState } from 'react'
import { useSimStore } from '../state/store'
import type { PhylogenyNode } from '../sim/phylogeny'
import { HELP } from './help-text'

type TraitKey = 'speed' | 'resistance' | 'metabolism' | 'reproduction'

const TRAIT_INDEX: Record<TraitKey, number> = {
  speed: 0, resistance: 1, metabolism: 2, reproduction: 3,
}

function geneToColor(gene: number): string {
  const hue = Math.round((1 - gene / 4294967295) * 120)  // 120=green (low), 0=red (high)
  return `hsl(${hue}, 75%, 55%)`
}

function drawDendrogram(
  canvas: HTMLCanvasElement,
  tree: Record<number, PhylogenyNode>,
  traitIdx: number,
): void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)

  const nodes = Object.values(tree)
  if (nodes.length === 0) return

  const leaves = nodes.filter(n => n.children.length === 0)
  if (leaves.length === 0) return

  const maxTick = Math.max(...nodes.map(n => n.tick), 1)
  const W = canvas.width
  const H = canvas.height

  // Assign Y to leaves (evenly spaced)
  const nodeY = new Map<number, number>()
  leaves.forEach((leaf, i) => {
    nodeY.set(leaf.id, (i + 0.5) * (H / leaves.length))
  })

  // Propagate Y up to internal nodes (average of children)
  for (let pass = 0; pass < 200; pass++) {
    for (const node of nodes) {
      if (nodeY.has(node.id)) continue
      const childYs = node.children
        .map(cid => nodeY.get(cid))
        .filter((y): y is number => y !== undefined)
      if (childYs.length > 0) {
        nodeY.set(node.id, childYs.reduce((a, b) => a + b, 0) / childYs.length)
      }
    }
  }

  // Draw edges: horizontal segment + vertical fork connector
  for (const node of nodes) {
    const y = nodeY.get(node.id)
    if (y === undefined || node.parentId === -1) continue
    const parent = tree[node.parentId]
    if (!parent) continue
    const parentY = nodeY.get(node.parentId)
    if (parentY === undefined) continue

    const x       = 2 + (node.tick   / maxTick) * (W - 4)
    const parentX = 2 + (parent.tick / maxTick) * (W - 4)

    ctx.strokeStyle = geneToColor(node.genes[traitIdx])
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(parentX, parentY)
    ctx.lineTo(parentX, y)   // vertical connector at fork
    ctx.lineTo(x, y)         // horizontal to this node
    ctx.stroke()
  }
}

export function PhylogenyPanel() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const phylogeny = useSimStore(s => s.phylogeny)
  const [trait, setTrait] = useState<TraitKey>('resistance')

  useEffect(() => {
    if (!canvasRef.current || !phylogeny) return
    const canvas = canvasRef.current
    canvas.width  = canvas.offsetWidth || 300
    canvas.height = 200
    drawDendrogram(canvas, phylogeny, TRAIT_INDEX[trait])
  }, [phylogeny, trait])

  return (
    <div
      title={HELP.phylogeny}
      style={{ fontFamily: 'monospace', fontSize: 11, background: '#111', padding: 8, borderRadius: 4 }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
        <span style={{ color: '#888', fontSize: 10 }}>Phylogeny</span>
        <select
          value={trait}
          onChange={e => setTrait(e.target.value as TraitKey)}
          style={{
            background: '#222', color: '#aaa',
            border: '1px solid #444', borderRadius: 2,
            fontSize: 10, padding: '1px 4px',
          }}
        >
          <option value="speed">Speed</option>
          <option value="resistance">Resistance</option>
          <option value="metabolism">Metabolism</option>
          <option value="reproduction">Reproduction</option>
        </select>
      </div>
      {phylogeny
        ? <canvas ref={canvasRef} style={{ width: '100%', height: 200, display: 'block' }} />
        : <div style={{ color: '#555', fontSize: 10 }}>Waiting for first snapshot…</div>
      }
    </div>
  )
}
```

- [ ] **Step 2: Start dev server and verify the panel**

```bash
npm run dev
```

Open http://localhost:5173. Confirm:
- Phylogeny panel shows "Waiting for first snapshot…" on load
- After ~60 ticks (≈60 seconds at speed=1, or a few seconds at speed=10+), the canvas renders with coloured lines
- Changing the trait dropdown updates the branch colours
- Increasing speed accelerates tree growth

- [ ] **Step 3: Run full test suite**

```bash
npm test
```

Expected: all unit and shader tests PASS

- [ ] **Step 4: Commit**

```bash
git add src/ui/PhylogenyPanel.tsx
git commit -m "feat: PhylogenyPanel — canvas dendrogram with trait-colour toggle"
```

---

## Final Verification

- [ ] **Run full test suite**

```bash
npm test
```

Expected: all PASS

- [ ] **Visual check at http://localhost:5173**
  - Panel shows placeholder until tick 60
  - After 60 ticks: branching tree visible with coloured segments
  - Speed, Resistance, Metabolism, Reproduction dropdown changes segment colours
  - Old lineages and recent lineages both visible (mixed prune)
  - Panel tooltip shows phylogeny help text on hover
