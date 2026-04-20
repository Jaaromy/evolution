# Food Model — Spatial Grid Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the per-bacterium `food_reserve` (slot 22) with a 1024×1024 GPU storage buffer where food diffuses spatially and bacteria consume atomically from their current cell.

**Architecture:** Two ping-pong `u32` food buffers (foodBufA/foodBufB) mirror the existing bacteria ping-pong pattern. A GPU diffuse pass runs 5-point stencil each tick. The consume pass does a CAS loop on `array<atomic<u32>>` to safely consume `min(desired, available)`. Bacteria stride drops from 23 to 22 f32 slots.

**Tech Stack:** TypeScript, WebGPU/WGSL, Vitest (unit), Playwright (shader parity)

---

## File Map

**Modified:**
- `src/sim/constants.ts` — add FOOD_SCALE, FOOD_INITIAL_PER_CELL, FOOD_DIFFUSE_ALPHA; BACTERIA_STRIDE_F32 23→22
- `src/sim/seed.ts` — remove INITIAL_FOOD, remove `data[base + 22]` write
- `src/sim/passes/move.wgsl` — STRIDE 23u→22u
- `src/sim/passes/stress.wgsl` — STRIDE 23u→22u
- `src/sim/passes/reproduce.wgsl` — STRIDE 23u→22u
- `src/sim/passes/compact.wgsl` — STRIDE 23u→22u
- `src/sim/passes/consume.wgsl` — STRIDE 22u, remove FOOD_SLOT, add food `array<atomic<u32>>` binding, CAS loop
- `src/sim/passes/consume-pass.ts` — add `foodBuf: GPUBuffer` param to `run()`
- `src/sim/passes-ref/consume.ts` — signature `consumePass(bacterium, foodGrid: Uint32Array, metabolicCost?)`
- `src/sim/scheduler.ts` — add foodBufA/B, diffusePass, update tick order, remove old foodBuf, add addFood stub
- `test/unit/constants.test.ts` — update stride assertion
- `test/unit/pass-consume.test.ts` — pass food grid instead of slot 22
- `test/analytical/_sim-cpu.ts` — use Uint32Array food grid with FOOD_SCALE
- `test/golden/snapshot.test.ts` — re-baseline finalFreq
- `test/shader/consume-pass.spec.ts` — rewrite to use new API

**Created:**
- `src/sim/passes/food-diffuse.wgsl`
- `src/sim/passes/food-diffuse-pass.ts`
- `src/sim/passes-ref/food-diffuse.ts`
- `test/unit/pass-food-diffuse.test.ts`

---

### Task 1: Update constants and constants test

**Files:**
- Modify: `src/sim/constants.ts`
- Modify: `test/unit/constants.test.ts`

- [ ] **Step 1: Update `src/sim/constants.ts`**

Replace the entire file with:

```typescript
export const SIM_WIDTH = 1024
export const SIM_HEIGHT = 1024
export const MAX_BACTERIA = 1_048_576

const GENOME_SIZE = 16
export const GENOME_WORDS = GENOME_SIZE

// Bacteria buffer layout: x, y, energy, alive, id, parent_id, genome[16]
// slot 0:x  1:y  2:energy  3:alive  4:id  5:parent_id  6-21:genome
export const BACTERIA_STRIDE_F32   = 6 + GENOME_WORDS      // 22
export const BACTERIA_STRIDE_BYTES = BACTERIA_STRIDE_F32 * 4 // 88

export const STREAM_MOVE      = 0
export const STREAM_DEATH     = 1
export const STREAM_MUTATE    = 2
export const STREAM_REPRODUCE = 3

// IMPORTANT: hardcoded in src/sim/passes/reproduce.wgsl as const MAX_BIRTHS: u32 = 1024u
export const MAX_BIRTHS_PER_TICK = 1024

export const INITIAL_BACTERIA_COUNT   = 1024
export const MS_PER_SECOND            = 1000
export const STATS_INTERVAL_TICKS     = 60
export const PHYLOGENY_INTERVAL_TICKS = 60
export const U32_MAX                  = 0xFFFFFFFF
export const GENOME_HASH_MULTIPLIER   = 0x9e3779b9

export const DISH_CENTER_X = SIM_WIDTH  / 2  // 512
export const DISH_CENTER_Y = SIM_HEIGHT / 2  // 512
export const DISH_RADIUS   = SIM_WIDTH  / 2  // 512

// Food grid constants
export const FOOD_SCALE           = 1000     // raw u32 units per 1.0 food unit
export const FOOD_INITIAL_PER_CELL = 100 * FOOD_SCALE  // 100_000 raw units
export const FOOD_DIFFUSE_ALPHA   = 0.1
```

- [ ] **Step 2: Update `test/unit/constants.test.ts`**

```typescript
import { describe, it, expect } from 'vitest'
import { BACTERIA_STRIDE_F32, BACTERIA_STRIDE_BYTES, GENOME_WORDS, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS, FOOD_SCALE, FOOD_INITIAL_PER_CELL } from '../../src/sim/constants'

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

describe('dish geometry — must match move.wgsl hardcoded values', () => {
  it('DISH_CENTER_X is 512', () => { expect(DISH_CENTER_X).toBe(512) })
  it('DISH_CENTER_Y is 512', () => { expect(DISH_CENTER_Y).toBe(512) })
  it('DISH_RADIUS is 512',   () => { expect(DISH_RADIUS).toBe(512) })
})

describe('food constants', () => {
  it('FOOD_INITIAL_PER_CELL is 100 * FOOD_SCALE', () => {
    expect(FOOD_INITIAL_PER_CELL).toBe(100 * FOOD_SCALE)
  })
})
```

- [ ] **Step 3: Run tests and confirm they pass**

```bash
npm run test:unit -- --reporter=verbose test/unit/constants.test.ts
```

Expected: all PASS (stride is now 22).

- [ ] **Step 4: Commit**

```bash
git add src/sim/constants.ts test/unit/constants.test.ts
git commit -m "feat: BACTERIA_STRIDE_F32 23→22, add FOOD_SCALE constants"
```

---

### Task 2: Update STRIDE in all WGSL shaders

**Files:**
- Modify: `src/sim/passes/move.wgsl`
- Modify: `src/sim/passes/stress.wgsl`
- Modify: `src/sim/passes/reproduce.wgsl`
- Modify: `src/sim/passes/compact.wgsl`
- Modify: `src/sim/passes/consume.wgsl`

- [ ] **Step 1: Update `move.wgsl` line 66**

Change:
```wgsl
const STRIDE:    u32 = 23u;
```
To:
```wgsl
const STRIDE:    u32 = 22u;
```

- [ ] **Step 2: Update `stress.wgsl` line 36**

Change:
```wgsl
const STRIDE: u32 = 23u;
```
To:
```wgsl
const STRIDE: u32 = 22u;
```

- [ ] **Step 3: Update `reproduce.wgsl` line 36**

Change:
```wgsl
const STRIDE:         u32 = 23u;
```
To:
```wgsl
const STRIDE:         u32 = 22u;
```

- [ ] **Step 4: Update `compact.wgsl` line 2**

Change:
```wgsl
const STRIDE: u32 = 23u;
```
To:
```wgsl
const STRIDE: u32 = 22u;
```

- [ ] **Step 5: Update `consume.wgsl` — remove FOOD_SLOT, update STRIDE**

Change:
```wgsl
const STRIDE:            u32 = 23u;
const FOOD_SLOT:         u32 = 22u;
```
To:
```wgsl
const STRIDE:            u32 = 22u;
```

- [ ] **Step 6: Commit**

```bash
git add src/sim/passes/move.wgsl src/sim/passes/stress.wgsl src/sim/passes/reproduce.wgsl src/sim/passes/compact.wgsl src/sim/passes/consume.wgsl
git commit -m "feat: update STRIDE 23→22 in all WGSL shaders"
```

---

### Task 3: Update seed.ts

**Files:**
- Modify: `src/sim/seed.ts`

- [ ] **Step 1: Remove INITIAL_FOOD and slot 22 write from `src/sim/seed.ts`**

Replace entire file:

```typescript
import { BACTERIA_STRIDE_F32, GENOME_WORDS, SIM_WIDTH, SIM_HEIGHT } from './constants'

const INITIAL_ENERGY = 100.0

function mulberry32(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), 1 | s)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) >>> 0
    return (t ^ (t >>> 14)) >>> 0
  }
}

export function buildSeedData(count: number, seed: number): Float32Array {
  const data = new Float32Array(count * BACTERIA_STRIDE_F32)
  const rng = mulberry32(seed)

  for (let i = 0; i < count; i++) {
    const base = i * BACTERIA_STRIDE_F32
    data[base + 0] = (rng() / 0xFFFFFFFF) * SIM_WIDTH
    data[base + 1] = (rng() / 0xFFFFFFFF) * SIM_HEIGHT
    data[base + 2] = INITIAL_ENERGY
    data[base + 3] = 1
    for (let g = 0; g < GENOME_WORDS; g++) {
      data[base + 6 + g] = rng()
    }
  }
  return data
}

export function seedBacteria(
  device: GPUDevice,
  buffer: GPUBuffer,
  count: number,
  seed: number,
): void {
  const data = buildSeedData(count, seed)
  device.queue.writeBuffer(buffer, 0, data)
}
```

- [ ] **Step 2: Run seed unit tests**

```bash
npm run test:unit -- --reporter=verbose test/unit/seed.test.ts
```

Expected: all PASS.

- [ ] **Step 3: Commit**

```bash
git add src/sim/seed.ts
git commit -m "feat: remove food_reserve from seed — slot 22 no longer exists"
```

---

### Task 4: Food diffuse CPU reference + unit tests (TDD)

**Files:**
- Create: `src/sim/passes-ref/food-diffuse.ts`
- Create: `test/unit/pass-food-diffuse.test.ts`

- [ ] **Step 1: Write failing tests in `test/unit/pass-food-diffuse.test.ts`**

```typescript
import { describe, it, expect } from 'vitest'
import { foodDiffusePass } from '../../src/sim/passes-ref/food-diffuse'

const W = 1024
const DISH_CX = 512, DISH_CY = 512, DISH_R2 = 512 * 512

function makeGrid(fillValue: number): Uint32Array {
  const g = new Uint32Array(W * W)
  for (let y = 0; y < W; y++) {
    for (let x = 0; x < W; x++) {
      const dx = x - DISH_CX, dy = y - DISH_CY
      if (dx*dx + dy*dy <= DISH_R2) g[y*W+x] = fillValue
    }
  }
  return g
}

describe('foodDiffusePass', () => {
  it('uniform grid stays uniform inside dish', () => {
    const grid = makeGrid(100_000)
    const out = foodDiffusePass(grid, 0.1)
    // Center cell (512,512) should be unchanged
    expect(out[512 * W + 512]).toBe(100_000)
    // Spot near center
    expect(out[510 * W + 510]).toBe(100_000)
  })

  it('total food inside dish is conserved (within rounding)', () => {
    const grid = makeGrid(100_000)
    const before = grid.reduce((s, v) => s + v, 0)
    const out = foodDiffusePass(grid, 0.1)
    const after = out.reduce((s, v) => s + v, 0)
    // Allow small rounding loss from integer math
    expect(Math.abs(after - before)).toBeLessThan(W * W)
  })

  it('corner cells (outside dish) are always 0', () => {
    const grid = new Uint32Array(W * W).fill(100_000) // fill including corners
    const out = foodDiffusePass(grid, 0.1)
    // Top-left corner (0,0) is outside dish
    expect(out[0]).toBe(0)
    // Top-right corner
    expect(out[W - 1]).toBe(0)
  })

  it('food spreads from a single high cell to neighbors', () => {
    const grid = makeGrid(0)
    grid[512 * W + 512] = 10_000  // single hot cell at center
    const out = foodDiffusePass(grid, 0.1)
    // Center should decrease
    expect(out[512 * W + 512]).toBeLessThan(10_000)
    // Neighbors should gain food
    expect(out[511 * W + 512]).toBeGreaterThan(0)
    expect(out[513 * W + 512]).toBeGreaterThan(0)
  })
})
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
npm run test:unit -- --reporter=verbose test/unit/pass-food-diffuse.test.ts
```

Expected: FAIL — `foodDiffusePass` not found.

- [ ] **Step 3: Create `src/sim/passes-ref/food-diffuse.ts`**

```typescript
import { SIM_WIDTH, SIM_HEIGHT, DISH_CENTER_X, DISH_CENTER_Y, DISH_RADIUS } from '../constants'

const W = SIM_WIDTH
const H = SIM_HEIGHT
const DISH_R2 = DISH_RADIUS * DISH_RADIUS

export function foodDiffusePass(food: Uint32Array, alpha: number): Uint32Array {
  const out = new Uint32Array(W * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x
      const dx = x - DISH_CENTER_X
      const dy = y - DISH_CENTER_Y
      if (dx*dx + dy*dy > DISH_R2) {
        out[i] = 0
        continue
      }
      const center = food[i]
      const n = y > 0     ? food[(y-1)*W + x] : center
      const s = y < H-1   ? food[(y+1)*W + x] : center
      const e = x < W-1   ? food[y*W + x+1]   : center
      const w = x > 0     ? food[y*W + x-1]   : center
      const diff = Math.round(alpha * (n + s + e + w - 4 * center))
      out[i] = Math.max(0, center + diff)
    }
  }
  return out
}
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
npm run test:unit -- --reporter=verbose test/unit/pass-food-diffuse.test.ts
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes-ref/food-diffuse.ts test/unit/pass-food-diffuse.test.ts
git commit -m "feat: food diffuse CPU reference + unit tests"
```

---

### Task 5: Food diffuse GPU pass

**Files:**
- Create: `src/sim/passes/food-diffuse.wgsl`
- Create: `src/sim/passes/food-diffuse-pass.ts`

- [ ] **Step 1: Create `src/sim/passes/food-diffuse.wgsl`**

```wgsl
// food-diffuse.wgsl — 5-point stencil diffusion for the 1024×1024 food grid.
// Cells outside the circular dish boundary are zeroed to prevent food leakage.
// IMPORTANT: DISH_CENTER and DISH_RADIUS must match constants.ts values.

const GRID_W:   u32 = 1024u;
const GRID_H:   u32 = 1024u;
const DISH_CX:  i32 = 512;
const DISH_CY:  i32 = 512;
const DISH_R2:  i32 = 512 * 512;

struct Uniforms {
  alpha_scaled: u32,  // round(alpha * 1024)
}

@group(0) @binding(0) var<storage, read>       food_in:  array<u32>;
@group(0) @binding(1) var<storage, read_write> food_out: array<u32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= GRID_W * GRID_H) { return; }

  let x = i32(idx % GRID_W);
  let y = i32(idx / GRID_W);

  let dx = x - DISH_CX;
  let dy = y - DISH_CY;
  if (dx*dx + dy*dy > DISH_R2) {
    food_out[idx] = 0u;
    return;
  }

  let center = food_in[idx];
  let n = select(center, food_in[u32(y-1)*GRID_W + u32(x)], y > 0);
  let s = select(center, food_in[u32(y+1)*GRID_W + u32(x)], y < i32(GRID_H) - 1);
  let e = select(center, food_in[u32(y)*GRID_W + u32(x+1)], x < i32(GRID_W) - 1);
  let w = select(center, food_in[u32(y)*GRID_W + u32(x-1)], x > 0);

  let neighbor_sum = n + s + e + w;
  let center4      = center * 4u;

  if (neighbor_sum >= center4) {
    let gain = (neighbor_sum - center4) * uniforms.alpha_scaled / 1024u;
    food_out[idx] = center + gain;
  } else {
    let loss = (center4 - neighbor_sum) * uniforms.alpha_scaled / 1024u;
    food_out[idx] = select(0u, center - loss, center >= loss);
  }
}
```

- [ ] **Step 2: Create `src/sim/passes/food-diffuse-pass.ts`**

```typescript
import foodDiffuseWgslSrc from './food-diffuse.wgsl?raw'
import { FOOD_DIFFUSE_ALPHA } from '../constants'

const ALPHA_SCALED = Math.round(FOOD_DIFFUSE_ALPHA * 1024)

export class FoodDiffusePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: foodDiffuseWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(
    enc: GPUCommandEncoder,
    foodIn: GPUBuffer,
    foodOut: GPUBuffer,
    uniformsBuf: GPUBuffer,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: foodIn } },
        { binding: 1, resource: { buffer: foodOut } },
        { binding: 2, resource: { buffer: uniformsBuf } },
      ],
    })
    const pass = enc.beginComputePass()
    pass.setPipeline(this.pipeline!)
    pass.setBindGroup(0, bg)
    pass.dispatchWorkgroups(Math.ceil(1024 * 1024 / 64))
    pass.end()
  }

  static alphaScaled(): number { return ALPHA_SCALED }
}
```

- [ ] **Step 3: Commit**

```bash
git add src/sim/passes/food-diffuse.wgsl src/sim/passes/food-diffuse-pass.ts
git commit -m "feat: FoodDiffusePass GPU shader"
```

---

### Task 6: Update consume CPU reference + unit tests (TDD)

**Files:**
- Modify: `test/unit/pass-consume.test.ts`
- Modify: `src/sim/passes-ref/consume.ts`

- [ ] **Step 1: Rewrite `test/unit/pass-consume.test.ts`**

```typescript
import { describe, it, expect } from 'vitest'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { BACTERIA_STRIDE_F32, FOOD_SCALE } from '../../src/sim/constants'
import { traitMetabolism } from '../../src/sim/genome'

const ENERGY_PER_FOOD   = 10.0
const BASE_CONSUME_RATE = 1.0
const METABOLIC_COST    = 5.0

function makeBacterium(energy: number, metabolismGene: number, x = 512, y = 256): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = x; buf[1] = y; buf[2] = energy; buf[3] = 1
  buf[8] = metabolismGene
  return buf
}

function makeGrid(cellFood: number, x = 512, y = 256): Uint32Array {
  const grid = new Uint32Array(1024 * 1024)
  grid[Math.floor(y) * 1024 + Math.floor(x)] = Math.round(cellFood * FOOD_SCALE)
  return grid
}

describe('consumePass — analytical', () => {
  it('dead bacterium gains no energy, grid unchanged', () => {
    const bac = makeBacterium(50, 0x80000000)
    bac[3] = 0
    const grid = makeGrid(100)
    const cellBefore = grid[256 * 1024 + 512]
    const result = consumePass(bac, grid)
    expect(result[2]).toBe(50)
    expect(grid[256 * 1024 + 512]).toBe(cellBefore)
  })

  it('energy gain = min(metabolism * BASE_RATE, food) * ENERGY_PER_FOOD - METABOLIC_COST', () => {
    const metabolismGene = 0x80000000
    const cellFood = 5.0
    const bac = makeBacterium(100, metabolismGene)
    const grid = makeGrid(cellFood)
    const metabolism = traitMetabolism(metabolismGene)
    const result = consumePass(bac, grid)
    const expectedConsumed = Math.min(cellFood, BASE_CONSUME_RATE * metabolism)
    const expectedEnergy = 100 + expectedConsumed * ENERGY_PER_FOOD - METABOLIC_COST
    expect(result[2]).toBeCloseTo(expectedEnergy, 2)
  })

  it('cell food cannot go below 0', () => {
    const bac = makeBacterium(100, 0x80000000)
    const grid = makeGrid(0.01)  // very little food
    consumePass(bac, grid)
    expect(grid[256 * 1024 + 512]).toBeGreaterThanOrEqual(0)
  })

  it('bacterium starves when energy reaches 0 and food is empty', () => {
    const bac = makeBacterium(1, 0)  // energy=1, slow metabolism
    const grid = makeGrid(0)         // no food
    const result = consumePass(bac, grid)
    expect(result[3]).toBe(0)
    expect(result[2]).toBe(0)
  })

  it('fast metabolism consumes more food than slow', () => {
    const grid_fast = makeGrid(100)
    const grid_slow = makeGrid(100)
    consumePass(makeBacterium(100, 0x80000000), grid_fast)
    consumePass(makeBacterium(100, 0), grid_slow)
    const cell = 256 * 1024 + 512
    expect(grid_fast[cell]).toBeLessThan(grid_slow[cell])
  })

  it('two bacteria same cell — total consumed does not exceed available', () => {
    const available = 0.3  // small amount
    const grid = makeGrid(available)
    const cell = 256 * 1024 + 512
    const initialRaw = grid[cell]
    consumePass(makeBacterium(100, 0xFFFFFFFF), grid)  // max metabolism
    consumePass(makeBacterium(100, 0xFFFFFFFF), grid)  // second bacterium same cell
    expect(grid[cell]).toBeGreaterThanOrEqual(0)
    const totalConsumedRaw = initialRaw - grid[cell]
    expect(totalConsumedRaw).toBeLessThanOrEqual(initialRaw)
  })

  it('returns new Float32Array (does not mutate input)', () => {
    const bac = makeBacterium(100, 0x80000000)
    const grid = makeGrid(10)
    const result = consumePass(bac, grid)
    expect(result).not.toBe(bac)
    expect(bac[2]).toBe(100)
  })
})
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
npm run test:unit -- --reporter=verbose test/unit/pass-consume.test.ts
```

Expected: FAIL — wrong signature.

- [ ] **Step 3: Rewrite `src/sim/passes-ref/consume.ts`**

```typescript
import { traitMetabolism } from '../genome'
import { FOOD_SCALE } from '../constants'

const BASE_CONSUME_RATE = 1.0
const ENERGY_PER_FOOD   = 10.0
const METABOLIC_COST    = 5.0

export function consumePass(
  bacterium: Float32Array,
  foodGrid: Uint32Array,
  metabolicCost = METABOLIC_COST,
): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result

  const metabolismGene = bacterium[8]
  const metabolism = traitMetabolism(metabolismGene)
  const desiredRaw = Math.round(BASE_CONSUME_RATE * metabolism * FOOD_SCALE)

  const x = Math.max(0, Math.min(1023, Math.floor(bacterium[0])))
  const y = Math.max(0, Math.min(1023, Math.floor(bacterium[1])))
  const cell = y * 1024 + x

  const available = foodGrid[cell]
  const consumedRaw = Math.min(desiredRaw, available)
  foodGrid[cell] -= consumedRaw

  const consumed = consumedRaw / FOOD_SCALE
  const newEnergy = bacterium[2] + consumed * ENERGY_PER_FOOD - metabolicCost
  if (newEnergy <= 0) {
    result[2] = 0
    result[3] = 0
  } else {
    result[2] = newEnergy
  }
  return result
}
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
npm run test:unit -- --reporter=verbose test/unit/pass-consume.test.ts
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes-ref/consume.ts test/unit/pass-consume.test.ts
git commit -m "feat: consume CPU reference uses spatial food grid, remove slot 22"
```

---

### Task 7: Update consume GPU pass

**Files:**
- Modify: `src/sim/passes/consume.wgsl`
- Modify: `src/sim/passes/consume-pass.ts`
- Modify: `test/shader/consume-pass.spec.ts`

- [ ] **Step 1: Replace `src/sim/passes/consume.wgsl`**

```wgsl
// consume.wgsl — bacteria food consumption compute pass.
// Each alive bacterium reads its grid cell (floor(x) + floor(y)*1024),
// then uses a CAS loop to safely consume min(desired, available) food.

const GENE_METABOLISM:   u32 = 2u;
fn traitMetabolism(gene: u32) -> f32 { return 0.5 + (f32(gene) / 4294967295.0) * 1.5; }

const BASE_CONSUME_RATE: f32 = 1.0;
const ENERGY_PER_FOOD:   f32 = 10.0;
const METABOLIC_COST:    f32 = 5.0;
const FOOD_SCALE:        f32 = 1000.0;
const STRIDE:            u32 = 22u;
const GRID_W:            u32 = 1024u;

struct Uniforms {
  seed:  u32,
  tick:  u32,
  count: u32,
  _pad:  u32,
}

@group(0) @binding(0) var<storage, read>       bac_in:   array<f32>;
@group(0) @binding(1) var<storage, read_write> bac_out:  array<f32>;
@group(0) @binding(2) var<uniform>             uniforms: Uniforms;
@group(0) @binding(3) var<storage, read_write> food:     array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= uniforms.count) { return; }

  let base = idx * STRIDE;

  for (var i: u32 = 0u; i < STRIDE; i++) {
    bac_out[base + i] = bac_in[base + i];
  }

  let alive = bac_in[base + 3u];
  if (alive == 0.0) { return; }

  let metabolismGene = u32(bac_in[base + 8u]);
  let metabolism     = traitMetabolism(metabolismGene);
  let desired_raw    = u32(round(BASE_CONSUME_RATE * metabolism * FOOD_SCALE));

  let cx   = u32(clamp(i32(bac_in[base + 0u]), 0, 1023));
  let cy   = u32(clamp(i32(bac_in[base + 1u]), 0, 1023));
  let cell = cy * GRID_W + cx;

  // CAS loop: consume min(desired_raw, available) without underflow
  var old_food     = atomicLoad(&food[cell]);
  var consumed_raw = 0u;
  loop {
    consumed_raw = min(desired_raw, old_food);
    if (consumed_raw == 0u) { break; }
    let result = atomicCompareExchangeWeak(&food[cell], old_food, old_food - consumed_raw);
    if (result.exchanged) { break; }
    old_food = result.old_value;
  }

  let consumed   = f32(consumed_raw) / FOOD_SCALE;
  let new_energy = bac_in[base + 2u] + consumed * ENERGY_PER_FOOD - METABOLIC_COST;
  if (new_energy <= 0.0) {
    bac_out[base + 2u] = 0.0;
    bac_out[base + 3u] = 0.0;
  } else {
    bac_out[base + 2u] = new_energy;
  }
}
```

- [ ] **Step 2: Update `src/sim/passes/consume-pass.ts`**

```typescript
import consumeWgslSrc from './consume.wgsl?raw'

export class ConsumePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: consumeWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(
    enc: GPUCommandEncoder,
    from: GPUBuffer,
    to: GPUBuffer,
    uniformsBuf: GPUBuffer,
    foodBuf: GPUBuffer,
    count: number,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
        { binding: 3, resource: { buffer: foodBuf } },
      ],
    })
    const pass = enc.beginComputePass()
    pass.setPipeline(this.pipeline!)
    pass.setBindGroup(0, bg)
    pass.dispatchWorkgroups(Math.ceil(count / 64))
    pass.end()
  }
}
```

- [ ] **Step 3: Rewrite `test/shader/consume-pass.spec.ts`**

Note: food grid is 4MB (1024×1024 u32). Pass `{cellIdx, cellVal}` to page.evaluate instead of the full array — reconstruct the sparse grid inside the browser to avoid serializing 1M numbers.

```typescript
import { test, expect } from '@playwright/test'
import { BACTERIA_STRIDE_F32, FOOD_SCALE } from '../../src/sim/constants'
import { consumePass } from '../../src/sim/passes-ref/consume'
import { readFileSync } from 'fs'
import { fileURLToPath } from 'url'
import { dirname, resolve } from 'path'

const __dirname = dirname(fileURLToPath(import.meta.url))
const CONSUME_WGSL = readFileSync(resolve(__dirname, '../../src/sim/passes/consume.wgsl'), 'utf8')

function makeBacterium(opts: {
  x?: number; y?: number; energy?: number; alive?: number; metabolismGene?: number
}): Float32Array {
  const buf = new Float32Array(BACTERIA_STRIDE_F32)
  buf[0] = opts.x ?? 512.0; buf[1] = opts.y ?? 256.0
  buf[2] = opts.energy ?? 50.0; buf[3] = opts.alive ?? 1
  buf[8] = opts.metabolismGene ?? 0
  return buf
}

async function runConsumeGpu(
  page: import('@playwright/test').Page,
  wgsl: string,
  bacterium: Float32Array,
  uniforms: Uint32Array,
  foodCellIdx: number,
  foodCellVal: number,
): Promise<Float32Array | null> {
  const result = await page.evaluate(
    async ([wgsl, bacArr, uniArr, cellIdx, cellVal]: [string, number[], number[], number, number]) => {
      const adapter = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device  = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint32Array(uniArr)
      // Reconstruct sparse food grid inside browser — avoids serialising 4MB
      const foodData = new Uint32Array(1024 * 1024)
      foodData[cellIdx] = cellVal
      const byteSize = bacData.byteLength

      const inputBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf  = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf    = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)
      const foodBuf = device.createBuffer({ size: foodData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(foodBuf, 0, foodData)

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: foodBuf } },
        ],
      })
      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1); pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize)
      device.queue.submit([enc.finish()])
      await readBuf.mapAsync(GPUMapMode.READ)
      const out = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return out
    },
    [wgsl, Array.from(bacterium), Array.from(uniforms), foodCellIdx, foodCellVal] as [string, number[], number[], number, number],
  )
  return result ? new Float32Array(result) : null
}

test('consume pass: GPU energy gain matches CPU reference', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const BAC_X = 512, BAC_Y = 256
  const FOOD_UNITS = 5.0
  const cellIdx = Math.floor(BAC_Y) * 1024 + Math.floor(BAC_X)
  const cellVal = Math.round(FOOD_UNITS * FOOD_SCALE)

  const bacterium = makeBacterium({ x: BAC_X, y: BAC_Y, energy: 20.0, metabolismGene: 0x40000000 })
  const cpuGrid   = new Uint32Array(1024 * 1024); cpuGrid[cellIdx] = cellVal
  const cpuOut    = consumePass(new Float32Array(bacterium), cpuGrid)

  const gpuOut = await runConsumeGpu(page, CONSUME_WGSL, bacterium, new Uint32Array([42, 1, 1, 0]), cellIdx, cellVal)
  if (!gpuOut) { test.skip(true, 'WebGPU not available'); return }

  expect(gpuOut[2]).toBeCloseTo(cpuOut[2], 2)
  for (let i = 0; i < BACTERIA_STRIDE_F32; i++) {
    if (i === 2 || i === 3) continue
    expect(gpuOut[i]).toBe(bacterium[i])
  }
})

test('consume pass: dead bacterium is skipped', async ({ page }) => {
  await page.goto('http://localhost:5173')

  const bacterium = makeBacterium({ energy: 10.0, alive: 0, metabolismGene: 0x40000000 })
  const cellIdx   = Math.floor(256) * 1024 + Math.floor(512)
  const cellVal   = Math.round(100.0 * FOOD_SCALE)

  const gpuOut = await runConsumeGpu(page, CONSUME_WGSL, bacterium, new Uint32Array([1, 1, 1, 0]), cellIdx, cellVal)
  if (!gpuOut) { test.skip(true, 'WebGPU not available'); return }

  expect(gpuOut[2]).toBe(bacterium[2])  // energy unchanged — dead
})
```

- [ ] **Step 4: Run unit tests**

```bash
npm run test:unit
```

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes/consume.wgsl src/sim/passes/consume-pass.ts test/shader/consume-pass.spec.ts
git commit -m "feat: consume GPU pass reads from atomic food grid, remove slot 22"
```

---

### Task 8: Update `_sim-cpu.ts` to use Uint32Array food grid
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
          { binding: 3, resource: { buffer: foodBuf } },
        ],
      })

      const enc  = device.createCommandEncoder()
### Task 8: Update `_sim-cpu.ts` to use Uint32Array food grid

**Files:**
- Modify: `test/analytical/_sim-cpu.ts`

- [ ] **Step 1: Replace `test/analytical/_sim-cpu.ts`**

```typescript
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
```

- [ ] **Step 2: Run analytical tests**

```bash
npm run test:unit -- --reporter=verbose test/analytical/
```

Expected: all PASS (these tests don't depend on exact food dynamics, just population genetics).

- [ ] **Step 3: Commit**

```bash
git add test/analytical/_sim-cpu.ts
git commit -m "feat: _sim-cpu uses Uint32Array spatial food grid with FOOD_SCALE"
```

---

### Task 9: Wire scheduler

**Files:**
- Modify: `src/sim/scheduler.ts`

- [ ] **Step 1: Replace `src/sim/scheduler.ts`**

```typescript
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

  private baseUniformsBuf!:      GPUBuffer
  private stressUniformsBuf!:    GPUBuffer
  private reproduceUniformsBuf!: GPUBuffer
  private compactUniformsBuf!:   GPUBuffer
  private foodDiffuseUniformsBuf!: GPUBuffer
  private counterBuf!:           GPUBuffer
  private countStaging!:         GPUBuffer
  private birthCountStaging!:    GPUBuffer
  private birthEventsBuf!:       GPUBuffer
  private birthEventsStaging!:   GPUBuffer
  private foodBufA!:             GPUBuffer
  private foodBufB!:             GPUBuffer

  private movePass      = new MovePass()
  private consumePass   = new ConsumePass()
  private stressPass    = new StressPass()
  private reproducePass = new ReproducePass()
  private compactPass   = new CompactPass()
  private diffusePass   = new FoodDiffusePass()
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

  /** Add food within a circular region. For future pipette tool (bug 16). */
  addFood(cx: number, cy: number, radius: number, amountRaw: number): void {
    // Patches foodBufA via writeBuffer. Implemented when pipette UI is added.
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

    if (this.tick % STATS_INTERVAL_TICKS === 0 && this.count > 0) {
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
}
```

- [ ] **Step 2: Run unit tests**

```bash
npm run test:unit
```

Expected: all PASS.

- [ ] **Step 3: Commit**

```bash
git add src/sim/scheduler.ts
git commit -m "feat: wire food grid into scheduler — diffuse pass, atomic consume, ping-pong swap"
```

---

### Task 10: Re-baseline golden snapshot

**Files:**
- Modify: `test/golden/snapshot.test.ts`

- [ ] **Step 1: Run the golden test to get the new value**

```bash
npm run test:unit -- --reporter=verbose test/golden/snapshot.test.ts 2>&1 | grep -A5 "Expected\|Received\|toBeCloseTo"
```

The test will fail showing the new `finalFreq` value. Copy it.

- [ ] **Step 2: Update `test/golden/snapshot.test.ts` with the new value**

Replace the `toBeCloseTo` assertion value with the captured result:

```typescript
// DO NOT update this value to make the test pass — investigate divergence instead.
expect(finalFreq).toBeCloseTo(<NEW_VALUE_FROM_STEP_1>, 4)
```

- [ ] **Step 3: Run all unit tests**

```bash
npm run test:unit
```

Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add test/golden/snapshot.test.ts
git commit -m "test: re-baseline golden snapshot after food model spatial grid change"
```
