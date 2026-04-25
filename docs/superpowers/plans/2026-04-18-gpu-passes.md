# GPU Compute Passes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire five GPU compute passes (move, consume, stress, reproduce, compact) so bacteria visibly move and evolve, with stats readback feeding the sidebar panels.

**Architecture:** All five passes use ping-pong buffers (read from one, write to the other). No CPU bridge — children are written directly by the reproduce shader into the output buffer. Compact atomically packs live bacteria. Single GPU submit per tick, one `mapAsync` at the end reads the new population count. `bacteria.a` is always the canonical read buffer after `swap()`.

**Tech Stack:** WebGPU (WGSL), TypeScript, Vite (`?raw` imports), Zustand, Playwright (shader tests)

---

## Key Design Facts (read before coding)

### Ping-pong sequence per tick
```
bacteria.a = current gen (after swap from last tick)

move:     reads bacteria.a  → writes bacteria.b
consume:  reads bacteria.b  → writes bacteria.a
stress:   reads bacteria.a  → writes bacteria.b
reproduce: reads bacteria.b → writes bacteria.a  (parents at 0..count-1, children at count+)
compact:  reads bacteria.a  → writes bacteria.b
swap() → bacteria.a = compacted
```

### Binding layouts (match test expectations exactly)
| Pass | B0 | B1 | B2 | B3 |
|------|----|----|----|-----|
| move | bacteria_in (read) | bacteria_out (read_write) | Uniforms 16B | — |
| consume | bacteria_in (read) | bacteria_out (read_write) | Uniforms 16B | food (read) |
| stress | bacteria_in (read) | bacteria_out (read_write) | Uniforms 32B | — |
| reproduce | bacteria_in (read) | bacteria_out (read_write) | Uniforms 32B | counter (atomic) |
| compact | bacteria_in (read) | bacteria_out (read_write) | Uniforms 16B | counter (atomic) |

### Uniforms structs (MUST match test buffer sizes)
```wgsl
// move/consume/compact — 16 bytes
struct Uniforms { seed: u32, tick: u32, count: u32, _pad: u32 }

// stress — 32 bytes
struct Uniforms { seed: u32, tick: u32, count: u32, _pad: u32,
                  stressor: f32, _p1: u32, _p2: u32, _p3: u32 }

// reproduce — 32 bytes
struct Uniforms { seed: u32, tick: u32, count: u32, next_id: u32,
                  mutation_rate: f32, _p1: u32, _p2: u32, _p3: u32 }
```

### Reproduce counter
Counter buffer initialized to `count` before dispatch. Children atomically claim slots count, count+1, … via `atomicAdd`. Counter ends at count + childCount.

### Compact counter
Counter buffer **cleared** (enc.clearBuffer) before dispatch. Starts at 0. Ends at new live count. This value is read by the scheduler to track population.

### WGSL files are self-contained
Tests pass raw WGSL (`readFileSync`) directly to `createShaderModule`. Each `.wgsl` file includes Philox and genome helpers inline.

### Garbage slot prevention
Before reproduce runs, `enc.clearBuffer(bacteria.b_destination, count * STRIDE_BYTES, MAX_BIRTHS * STRIDE_BYTES)` zeros out the child slots in the output buffer so compact doesn't pick up stale alive=1 data.

Wait — in the ping-pong sequence, reproduce **reads** bacteria.b and **writes** bacteria.a. So we must clear bacteria.a's child slots (not b's). The clear must happen **after** consume writes bacteria.a[0..count-1] and **before** reproduce writes bacteria.a[count+]. Place the clearBuffer in the enc after the consume pass ends and before the reproduce dispatch.

---

## File Map

| File | Action |
|------|--------|
| `src/sim/bacteria-buffer.ts` | Remove `birthEvents`, `birthCountBuf` — not needed |
| `src/sim/passes/move.wgsl` | Create (self-contained) |
| `src/sim/passes/move-pass.ts` | Create |
| `src/sim/passes/consume.wgsl` | Create (self-contained, with food binding) |
| `src/sim/passes/consume-pass.ts` | Create |
| `src/sim/passes/stress.wgsl` | Create (self-contained, 32B uniforms) |
| `src/sim/passes/stress-pass.ts` | Create |
| `src/sim/passes/reproduce.wgsl` | Create (self-contained, ping-pong, counter) |
| `src/sim/passes/reproduce-pass.ts` | Create |
| `src/sim/passes/compact.wgsl` | Create (self-contained, counter) |
| `src/sim/passes/compact-pass.ts` | Create |
| `src/sim/scheduler.ts` | Rewrite |
| `src/sim/stats.ts` | Implement |
| `src/ui/PetriCanvas.tsx` | Update for async scheduler |
| `test/shader/move-pass.spec.ts` | Add analytical test |

---

## Task 1: Simplify BacteriaBuffers

**Files:** Modify `src/sim/bacteria-buffer.ts`

- [ ] **Step 1: Replace bacteria-buffer.ts**

```typescript
import type { GpuContext } from './gpu-context'
import { MAX_BACTERIA, BACTERIA_STRIDE_BYTES } from './constants'

export interface BacteriaBuffers {
  a: GPUBuffer
  b: GPUBuffer
  countBuffer: GPUBuffer
  read: GPUBuffer
  swap(): void
}

export function createBacteriaBuffers(ctx: GpuContext, capacity = MAX_BACTERIA): BacteriaBuffers {
  const size = capacity * BACTERIA_STRIDE_BYTES
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  let current = ctx.device.createBuffer({ size, usage, label: 'bacteria-a' })
  let next    = ctx.device.createBuffer({ size, usage, label: 'bacteria-b' })
  const countBuffer = ctx.device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    label: 'bacteria-count',
  })
  const read = ctx.device.createBuffer({
    size: 64 * BACTERIA_STRIDE_BYTES,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    label: 'bacteria-read',
  })
  return {
    get a() { return current },
    get b() { return next },
    countBuffer,
    read,
    swap() { [current, next] = [next, current] },
  }
}
```

- [ ] **Step 2: Commit**

```bash
git add src/sim/bacteria-buffer.ts
git commit -m "refactor: simplify BacteriaBuffers — remove unused birthEvents"
```

---

## Task 2: Add analytical move test

**Files:** Modify `test/shader/move-pass.spec.ts`

Precomputed values (hardcode exactly as shown):
- `Philox4x32(ctr=(0,7,0,0), key=(12345,0))[0] = 0x968FAA0E = 2525997582`
- `angle = 2525997582 / 4294967295 * 2π = 3.6953275317533154`
- `speed = 0x40000000 / 4294967295 * 2.0 = 0.5000000001164153`
- `EXPECTED_X = 511.5747167961906`
- `EXPECTED_Y = 255.73706617434416`

- [ ] **Step 1: Add test at bottom of move-pass.spec.ts**

```typescript
test('move pass: analytically-derived position matches GPU output', async ({ page }) => {
  await page.goto('http://localhost:5173')

  // Precomputed: Philox4x32(ctr=(id=0,tick=7,stream=0,0), key=(seed=12345,0))[0] = 0x968FAA0E
  // angle = 0x968FAA0E / 0xFFFFFFFF * TAU = 3.6953275317533154
  // speed = 0x40000000 / 0xFFFFFFFF * 2.0 = 0.5000000001164153
  const EXPECTED_X = 511.5747167961906
  const EXPECTED_Y = 255.73706617434416
  const TOLERANCE  = 1e-3

  const bacterium = new Float32Array(BACTERIA_STRIDE_F32)
  bacterium[0] = 512.0
  bacterium[1] = 256.0
  bacterium[3] = 1            // alive
  bacterium[6] = 0x40000000  // GENE_SPEED

  const uniforms = new Uint32Array([12345, 7, 1, 0])
  const wgslSrc  = MOVE_WGSL

  const gpuResult = await page.evaluate(
    async ([wgsl, bacArr, uniArr]: [string, number[], number[]]) => {
      const STRIDE   = 22
      const adapter  = await navigator.gpu?.requestAdapter()
      if (!adapter) return null
      const device   = await adapter.requestDevice()

      const bacData  = new Float32Array(bacArr)
      const uniData  = new Uint32Array(uniArr)
      const byteSize = bacData.byteLength

      const inputBuf  = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(inputBuf, 0, bacData)
      const outputBuf = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
      const readBuf   = device.createBuffer({ size: byteSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const uniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      device.queue.writeBuffer(uniformBuf, 0, uniData)

      const module   = device.createShaderModule({ code: wgsl })
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inputBuf } },
          { binding: 1, resource: { buffer: outputBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
        ],
      })
      const enc  = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(outputBuf, 0, readBuf, 0, byteSize)
      device.queue.submit([enc.finish()])

      await readBuf.mapAsync(GPUMapMode.READ)
      const result = Array.from(new Float32Array(readBuf.getMappedRange().slice(0)))
      readBuf.unmap()
      return result
    },
    [wgslSrc, Array.from(bacterium), Array.from(uniforms)] as [string, number[], number[]],
  )

  if (gpuResult === null) { test.skip(true, 'WebGPU unavailable'); return }

  const out = new Float32Array(gpuResult)
  expect(Math.abs(out[0] - EXPECTED_X)).toBeLessThan(TOLERANCE)
  expect(Math.abs(out[1] - EXPECTED_Y)).toBeLessThan(TOLERANCE)
})
```

- [ ] **Step 2: Verify test fails (move.wgsl missing)**

```bash
npm run test:shader -- --grep "analytically"
```

Expected: error — cannot find `src/sim/passes/move.wgsl`

- [ ] **Step 3: Commit**

```bash
git add test/shader/move-pass.spec.ts
git commit -m "test: add analytically-derived position check for move pass"
```

---

## Task 3: move.wgsl + move-pass.ts

**Files:** Create `src/sim/passes/move.wgsl`, `src/sim/passes/move-pass.ts`

- [ ] **Step 1: Create src/sim/passes/move.wgsl**

```wgsl
// Philox 4×32-10 counter-based PRNG
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

fn mulhi32(a: u32, b: u32) -> u32 {
  let a_lo = a & 0xFFFFu; let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu; let b_hi = b >> 16u;
  let lo_lo = a_lo * b_lo; let lo_hi = a_lo * b_hi;
  let hi_lo = a_hi * b_lo; let hi_hi = a_hi * b_hi;
  let mid = (lo_lo >> 16u) + (lo_hi & 0xFFFFu) + (hi_lo & 0xFFFFu);
  return hi_hi + (lo_hi >> 16u) + (hi_lo >> 16u) + (mid >> 16u);
}
fn philox4x32round(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let hi0 = mulhi32(PHILOX_M0, ctr.x); let lo0 = PHILOX_M0 * ctr.x;
  let hi1 = mulhi32(PHILOX_M1, ctr.z); let lo1 = PHILOX_M1 * ctr.z;
  return vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}
fn philox4x32(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  var c = ctr; var k = key;
  for (var r: u32 = 0u; r < 10u; r++) {
    k = vec2<u32>(k.x + PHILOX_W0, k.y + PHILOX_W1);
    c = philox4x32round(c, k);
  }
  return c;
}
fn rngForBacterium(seed: u32, id: u32, tick: u32, stream: u32) -> vec4<u32> {
  return philox4x32(vec4<u32>(id, tick, stream, 0u), vec2<u32>(seed, 0u));
}

// Genome trait
fn traitSpeed(gene: u32) -> f32 { return f32(gene) / 4294967295.0; }

// Move pass
const STRIDE:    u32 = 22u;
const SIM_W:     f32 = 1024.0;
const SIM_H:     f32 = 1024.0;
const MAX_SPEED: f32 = 2.0;
const TAU:       f32 = 6.283185307179586;

struct Uniforms { seed: u32, tick: u32, count: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;

fn loadGene(v: f32) -> u32 { return u32(min(v, 4294967295.0)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base = i * STRIDE;
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[base + j] = bacteria_in[base + j];
  }
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }
  let speed = traitSpeed(loadGene(bacteria_in[base + 6u])) * MAX_SPEED;
  if (speed == 0.0) { return; }
  let rng   = rngForBacterium(uniforms.seed, i, uniforms.tick, 0u);
  let angle = (f32(rng.x) / 4294967295.0) * TAU;
  bacteria_out[base + 0u] = clamp(bacteria_in[base + 0u] + cos(angle) * speed, 0.0, SIM_W);
  bacteria_out[base + 1u] = clamp(bacteria_in[base + 1u] + sin(angle) * speed, 0.0, SIM_H);
}
```

- [ ] **Step 2: Create src/sim/passes/move-pass.ts**

```typescript
import moveWgslSrc from './move.wgsl?raw'
import type { BacteriaBuffers } from '../bacteria-buffer'

export class MovePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: moveWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(enc: GPUCommandEncoder, from: GPUBuffer, to: GPUBuffer, uniformsBuf: GPUBuffer, count: number): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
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

- [ ] **Step 3: Run move tests**

```bash
npm run test:shader -- --grep "move pass"
```

Expected: all move pass tests PASS (including analytically-derived test)

- [ ] **Step 4: Commit**

```bash
git add src/sim/passes/move.wgsl src/sim/passes/move-pass.ts
git commit -m "feat: move GPU compute pass"
```

---

## Task 4: consume.wgsl + consume-pass.ts

**Files:** Create `src/sim/passes/consume.wgsl`, `src/sim/passes/consume-pass.ts`

The consume pass takes a food buffer (f32 per bacterium). In tests this is per-bacterium food. In production the scheduler fills a buffer with 1.0 per slot (uniform food).

Note: consume is ping-pong (reads from one buffer, writes to another) — the test has separate inputBuf and outputBuf.

- [ ] **Step 1: Verify consume test fails**

```bash
npm run test:shader -- --grep "consume pass"
```

Expected: FAIL

- [ ] **Step 2: Create src/sim/passes/consume.wgsl**

```wgsl
// Genome trait
fn traitMetabolism(gene: u32) -> f32 { return 0.5 + (f32(gene) / 4294967295.0) * 1.5; }

// Consume pass
const STRIDE:            u32 = 22u;
const BASE_CONSUME_RATE: f32 = 1.0;
const ENERGY_PER_FOOD:   f32 = 10.0;

struct Uniforms { seed: u32, tick: u32, count: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;
@group(0) @binding(3) var<storage, read>       food:         array<f32>;

fn loadGene(v: f32) -> u32 { return u32(min(v, 4294967295.0)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base = i * STRIDE;
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[base + j] = bacteria_in[base + j];
  }
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }
  let metabolism = traitMetabolism(loadGene(bacteria_in[base + 8u]));
  let foodAtCell = food[i];
  let consumed   = min(BASE_CONSUME_RATE * metabolism, foodAtCell);
  bacteria_out[base + 2u] = bacteria_in[base + 2u] + consumed * ENERGY_PER_FOOD;
}
```

- [ ] **Step 3: Create src/sim/passes/consume-pass.ts**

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

- [ ] **Step 4: Run consume tests**

```bash
npm run test:shader -- --grep "consume pass"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes/consume.wgsl src/sim/passes/consume-pass.ts
git commit -m "feat: consume GPU compute pass"
```

---

## Task 5: stress.wgsl + stress-pass.ts

**Files:** Create `src/sim/passes/stress.wgsl`, `src/sim/passes/stress-pass.ts`

- [ ] **Step 1: Verify stress test fails**

```bash
npm run test:shader -- --grep "stress pass"
```

Expected: FAIL

- [ ] **Step 2: Create src/sim/passes/stress.wgsl**

```wgsl
// Philox 4×32-10
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

fn mulhi32(a: u32, b: u32) -> u32 {
  let a_lo = a & 0xFFFFu; let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu; let b_hi = b >> 16u;
  let lo_lo = a_lo * b_lo; let lo_hi = a_lo * b_hi;
  let hi_lo = a_hi * b_lo; let hi_hi = a_hi * b_hi;
  let mid = (lo_lo >> 16u) + (lo_hi & 0xFFFFu) + (hi_lo & 0xFFFFu);
  return hi_hi + (lo_hi >> 16u) + (hi_lo >> 16u) + (mid >> 16u);
}
fn philox4x32round(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let hi0 = mulhi32(PHILOX_M0, ctr.x); let lo0 = PHILOX_M0 * ctr.x;
  let hi1 = mulhi32(PHILOX_M1, ctr.z); let lo1 = PHILOX_M1 * ctr.z;
  return vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}
fn philox4x32(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  var c = ctr; var k = key;
  for (var r: u32 = 0u; r < 10u; r++) {
    k = vec2<u32>(k.x + PHILOX_W0, k.y + PHILOX_W1);
    c = philox4x32round(c, k);
  }
  return c;
}
fn rngForBacterium(seed: u32, id: u32, tick: u32, stream: u32) -> vec4<u32> {
  return philox4x32(vec4<u32>(id, tick, stream, 0u), vec2<u32>(seed, 0u));
}

// Genome trait
fn traitResistance(gene: u32) -> f32 { return f32(gene) / 4294967295.0; }

// Stress pass
const STRIDE: u32 = 22u;
const HILL_K: f32 = 0.3;
const HILL_N: f32 = 2.0;

struct Uniforms {
  seed: u32, tick: u32, count: u32, _pad: u32,
  stressor: f32, _p1: u32, _p2: u32, _p3: u32,
}

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;

fn loadGene(v: f32) -> u32 { return u32(min(v, 4294967295.0)); }

fn hillDeathProb(stressor: f32, resistance: f32) -> f32 {
  if (stressor <= 0.0) { return 0.0; }
  let sn = pow(stressor, HILL_N);
  let kn = pow(HILL_K, HILL_N);
  return (sn / (kn + sn)) * (1.0 - resistance);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base = i * STRIDE;
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[base + j] = bacteria_in[base + j];
  }
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }
  let resistance = traitResistance(loadGene(bacteria_in[base + 7u]));
  let pDeath     = hillDeathProb(uniforms.stressor, resistance);
  let threshold  = u32(round(pDeath * 4294967295.0));
  let rng        = rngForBacterium(uniforms.seed, i, uniforms.tick, 1u);
  if (rng.x < threshold) {
    bacteria_out[base + 3u] = 0.0;
    bacteria_out[base + 2u] = 0.0;
  }
}
```

- [ ] **Step 3: Create src/sim/passes/stress-pass.ts**

```typescript
import stressWgslSrc from './stress.wgsl?raw'

export class StressPass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: stressWgslSrc })
    this.pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
  }

  run(enc: GPUCommandEncoder, from: GPUBuffer, to: GPUBuffer, uniformsBuf: GPUBuffer, count: number): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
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

- [ ] **Step 4: Run stress tests**

```bash
npm run test:shader -- --grep "stress pass"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes/stress.wgsl src/sim/passes/stress-pass.ts
git commit -m "feat: stress GPU compute pass"
```

---

## Task 6: reproduce.wgsl + reproduce-pass.ts

**Files:** Create `src/sim/passes/reproduce.wgsl`, `src/sim/passes/reproduce-pass.ts`

Key: reads bacteria_in (b), writes all bacteria to bacteria_out (a). Counter initialized to `count` (children start at slot count+). Writes child id = `next_id + slot - count`.

- [ ] **Step 1: Verify reproduce test fails**

```bash
npm run test:shader -- --grep "reproduce pass"
```

Expected: FAIL

- [ ] **Step 2: Create src/sim/passes/reproduce.wgsl**

```wgsl
// Philox 4×32-10
const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

fn mulhi32(a: u32, b: u32) -> u32 {
  let a_lo = a & 0xFFFFu; let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu; let b_hi = b >> 16u;
  let lo_lo = a_lo * b_lo; let lo_hi = a_lo * b_hi;
  let hi_lo = a_hi * b_lo; let hi_hi = a_hi * b_hi;
  let mid = (lo_lo >> 16u) + (lo_hi & 0xFFFFu) + (hi_lo & 0xFFFFu);
  return hi_hi + (lo_hi >> 16u) + (hi_lo >> 16u) + (mid >> 16u);
}
fn philox4x32round(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let hi0 = mulhi32(PHILOX_M0, ctr.x); let lo0 = PHILOX_M0 * ctr.x;
  let hi1 = mulhi32(PHILOX_M1, ctr.z); let lo1 = PHILOX_M1 * ctr.z;
  return vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
}
fn philox4x32(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  var c = ctr; var k = key;
  for (var r: u32 = 0u; r < 10u; r++) {
    k = vec2<u32>(k.x + PHILOX_W0, k.y + PHILOX_W1);
    c = philox4x32round(c, k);
  }
  return c;
}
fn rngForBacterium(seed: u32, id: u32, tick: u32, stream: u32) -> vec4<u32> {
  return philox4x32(vec4<u32>(id, tick, stream, 0u), vec2<u32>(seed, 0u));
}

// Genome traits
fn traitReproduction(gene: u32) -> f32 { return 1.0 + (f32(gene) / 4294967295.0) * 2.0; }

// Reproduce pass
const STRIDE:         u32 = 22u;
const BASE_THRESHOLD: f32 = 200.0;
const MAX_BIRTHS:     u32 = 1024u;

struct Uniforms {
  seed: u32, tick: u32, count: u32, next_id: u32,
  mutation_rate: f32, _p1: u32, _p2: u32, _p3: u32,
}

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;
@group(0) @binding(3) var<storage, read_write> out_count:    atomic<u32>;

fn loadGene(v: f32) -> u32 { return u32(min(v, 4294967295.0)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base = i * STRIDE;

  // Copy parent to output
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[base + j] = bacteria_in[base + j];
  }
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }

  let reproGene = loadGene(bacteria_in[base + 9u]);
  let threshold = traitReproduction(reproGene) * BASE_THRESHOLD;
  let energy    = bacteria_in[base + 2u];
  if (energy < threshold) { return; }

  bacteria_out[base + 2u] = energy * 0.5;

  let slot = atomicAdd(&out_count, 1u);
  if (slot >= out_count || (slot - uniforms.count) >= MAX_BIRTHS) { return; }

  let cbase    = slot * STRIDE;
  let child_id = uniforms.next_id + slot - uniforms.count;

  bacteria_out[cbase + 0u] = bacteria_in[base + 0u];
  bacteria_out[cbase + 1u] = bacteria_in[base + 1u];
  bacteria_out[cbase + 2u] = bacteria_out[base + 2u];
  bacteria_out[cbase + 3u] = 1.0;
  bacteria_out[cbase + 4u] = f32(child_id);
  bacteria_out[cbase + 5u] = bacteria_in[base + 4u];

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
}
```

Note: the condition `slot >= out_count` was wrong. Use `(slot - uniforms.count) >= MAX_BIRTHS` to cap children. Fix:

```wgsl
  let slot = atomicAdd(&out_count, 1u);
  if (slot - uniforms.count >= MAX_BIRTHS) { return; }
```

Replace the slot check line above with just:
```wgsl
  let slot = atomicAdd(&out_count, 1u);
  if (slot - uniforms.count >= MAX_BIRTHS) { return; }
```

(Remove the `slot >= out_count ||` part — that comparison was incorrect.)

- [ ] **Step 3: Create src/sim/passes/reproduce-pass.ts**

```typescript
import reproduceWgslSrc from './reproduce.wgsl?raw'

export class ReproducePass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: reproduceWgslSrc })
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
    counterBuf: GPUBuffer,
    count: number,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
        { binding: 3, resource: { buffer: counterBuf } },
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

- [ ] **Step 4: Run reproduce tests**

```bash
npm run test:shader -- --grep "reproduce pass"
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes/reproduce.wgsl src/sim/passes/reproduce-pass.ts
git commit -m "feat: reproduce GPU compute pass"
```

---

## Task 7: compact.wgsl + compact-pass.ts

**Files:** Create `src/sim/passes/compact.wgsl`, `src/sim/passes/compact-pass.ts`

- [ ] **Step 1: Verify compact test fails**

```bash
npm run test:shader -- --grep "compact pass"
```

Expected: FAIL

- [ ] **Step 2: Create src/sim/passes/compact.wgsl**

```wgsl
// Compact pass — no Philox or genome traits needed
const STRIDE: u32 = 22u;

struct Uniforms { seed: u32, tick: u32, count: u32, _pad: u32 }

@group(0) @binding(0) var<storage, read>       bacteria_in:  array<f32>;
@group(0) @binding(1) var<storage, read_write> bacteria_out: array<f32>;
@group(0) @binding(2) var<uniform>             uniforms:     Uniforms;
@group(0) @binding(3) var<storage, read_write> out_count:    atomic<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uniforms.count) { return; }
  let base  = i * STRIDE;
  let alive = u32(bacteria_in[base + 3u]);
  if (alive == 0u) { return; }
  let slot     = atomicAdd(&out_count, 1u);
  let out_base = slot * STRIDE;
  for (var j: u32 = 0u; j < STRIDE; j++) {
    bacteria_out[out_base + j] = bacteria_in[base + j];
  }
}
```

- [ ] **Step 3: Create src/sim/passes/compact-pass.ts**

```typescript
import compactWgslSrc from './compact.wgsl?raw'

export class CompactPass {
  private pipeline: GPUComputePipeline | null = null
  private device: GPUDevice | null = null

  async init(device: GPUDevice): Promise<void> {
    this.device = device
    const module = device.createShaderModule({ code: compactWgslSrc })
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
    counterBuf: GPUBuffer,
    count: number,
  ): void {
    const bg = this.device!.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: from } },
        { binding: 1, resource: { buffer: to } },
        { binding: 2, resource: { buffer: uniformsBuf } },
        { binding: 3, resource: { buffer: counterBuf } },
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

- [ ] **Step 4: Run compact tests**

```bash
npm run test:shader -- --grep "compact pass"
```

Expected: PASS

- [ ] **Step 5: Run all shader tests**

```bash
npm run test:shader
```

Expected: ALL tests pass

- [ ] **Step 6: Commit**

```bash
git add src/sim/passes/compact.wgsl src/sim/passes/compact-pass.ts
git commit -m "feat: compact GPU compute pass — all shader tests passing"
```

---

## Task 8: Rewrite Scheduler

**Files:** Rewrite `src/sim/scheduler.ts`

### Scheduler buffer summary
- `baseUniformsBuf` (16 bytes, UNIFORM): move, consume, compact — written `[seed, tick, count, 0]`
- `stressUniformsBuf` (32 bytes, UNIFORM): stress — written `[seed, tick, count, 0, stressor, 0, 0, 0]`
- `reproduceUniformsBuf` (32 bytes, UNIFORM): reproduce — written `[seed, tick, count, count, mutRate, 0, 0, 0]`
  (next_id = count, so children get ids count, count+1, …)
- `counterBuf` (4 bytes, STORAGE|COPY_SRC|COPY_DST): shared counter for reproduce then compact
- `countStaging` (4 bytes, MAP_READ|COPY_DST): read compact count after tick
- `foodBuf` (MAX_BACTERIA × 4 bytes, STORAGE): all 1.0 — passed to consume

### Tick sequence in runTick()
```
writeBuffer(baseUniformsBuf,      [seed, tick, count, 0])
writeBuffer(stressUniformsBuf,    [seed, tick, count, 0, stressor_f32, 0, 0, 0])
writeBuffer(reproduceUniformsBuf, [seed, tick, count, count, mutRate_f32, 0, 0, 0])
writeBuffer(counterBuf,           [count])           ← reproduce counter init

enc:
  move:     bacteria.a → bacteria.b   (baseUniformsBuf)
  consume:  bacteria.b → bacteria.a   (baseUniformsBuf, foodBuf)
  clearBuffer(bacteria.a, count*STRIDE_BYTES, MAX_BIRTHS*STRIDE_BYTES)   ← zero child slots
  stress:   bacteria.a → bacteria.b   (stressUniformsBuf)
  reproduce: bacteria.b → bacteria.a  (reproduceUniformsBuf, counterBuf)
  clearBuffer(counterBuf)             ← reset counter to 0 for compact
  compact:  bacteria.a → bacteria.b   (baseUniformsBuf[count updated], counterBuf, count+MAX_BIRTHS slots)
  copyBufferToBuffer(counterBuf → countStaging)

submit → await countStaging.mapAsync → count = new count
bacteria.swap()
tick++
```

Note: compact must process `count + MAX_BIRTHS_PER_TICK` slots (reproduce may have written children beyond slot `count`). Update `baseUniformsBuf` count field BEFORE compact dispatch. Since all writeBuffers run before the enc, write the compact count as a separate writeBuffer call with `count + MAX_BIRTHS_PER_TICK`.

Simplest approach: use a separate `compactUniformsBuf` (16 bytes) written with `[seed, tick, count + MAX_BIRTHS_PER_TICK, 0]` for compact. Four uniform buffers total.

- [ ] **Step 1: Write scheduler.ts**

```typescript
import type { GpuContext } from './gpu-context'
import type { BacteriaBuffers } from './bacteria-buffer'
import { BACTERIA_STRIDE_BYTES, BACTERIA_STRIDE_F32, MAX_BACTERIA, MAX_BIRTHS_PER_TICK } from './constants'
import { seedBacteria } from './seed'
import { MovePass } from './passes/move-pass'
import { ConsumePass } from './passes/consume-pass'
import { StressPass } from './passes/stress-pass'
import { ReproducePass } from './passes/reproduce-pass'
import { CompactPass } from './passes/compact-pass'
import { StatsCollector } from './stats'
import { useSimStore } from '../state/store'

export interface SchedulerConfig {
  seed: number
  speed: number
  paused: boolean
  stressor: number
  mutationRate: number
}

export class Scheduler {
  private tick  = 0
  private count = 0
  public config: SchedulerConfig

  private baseUniformsBuf!:     GPUBuffer
  private stressUniformsBuf!:   GPUBuffer
  private reproduceUniformsBuf!: GPUBuffer
  private compactUniformsBuf!:  GPUBuffer
  private counterBuf!:          GPUBuffer
  private countStaging!:        GPUBuffer
  private foodBuf!:             GPUBuffer

  private movePass     = new MovePass()
  private consumePass  = new ConsumePass()
  private stressPass   = new StressPass()
  private reproducePass = new ReproducePass()
  private compactPass  = new CompactPass()
  private stats!:      StatsCollector

  private stepPending = false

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

  async init(initialCount = 1024): Promise<void> {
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

    // Food buffer: uniform food = 1.0 for every slot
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
    const ticksToRun = Math.floor(this.config.speed * dtMs / 1000)
    if (ticksToRun === 0) return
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

    // Write uniform buffers (all queued before submit)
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

    // Reproduce counter: starts at count (children claim slots count, count+1, ...)
    device.queue.writeBuffer(this.counterBuf, 0, new Uint32Array([count]))

    const enc = device.createCommandEncoder()

    // Ping-pong: a→b→a→b→a→b
    this.movePass.run(enc, this.bacteria.a, this.bacteria.b, this.baseUniformsBuf, count)
    this.consumePass.run(enc, this.bacteria.b, this.bacteria.a, this.baseUniformsBuf, this.foodBuf, count)

    // Zero bacteria.a child slots BEFORE reproduce writes children there
    enc.clearBuffer(this.bacteria.a, count * BACTERIA_STRIDE_BYTES, MAX_BIRTHS_PER_TICK * BACTERIA_STRIDE_BYTES)

    this.stressPass.run(enc, this.bacteria.a, this.bacteria.b, this.stressUniformsBuf, count)
    this.reproducePass.run(enc, this.bacteria.b, this.bacteria.a, this.reproduceUniformsBuf, this.counterBuf, count)

    // Reset counter to 0 for compact
    enc.clearBuffer(this.counterBuf)
    this.compactPass.run(enc, this.bacteria.a, this.bacteria.b, this.compactUniformsBuf, this.counterBuf, compactCount)

    enc.copyBufferToBuffer(this.counterBuf, 0, this.countStaging, 0, 4)
    device.queue.submit([enc.finish()])

    await this.countStaging.mapAsync(GPUMapMode.READ)
    this.count = new Uint32Array(this.countStaging.getMappedRange())[0]
    this.countStaging.unmap()

    this.bacteria.swap()
    this.tick++

    if (this.tick % 60 === 0 && this.count > 0) {
      this.stats
        .requestSnapshot(this.tick, this.bacteria.a, this.count)
        .then(s => useSimStore.getState().setStats(s))
        .catch(() => {})
    }
  }

  reset(seed?: number): void {
    if (this.stepPending) return
    if (seed !== undefined) this.config.seed = seed
    this.tick  = 0
    this.count = 1024
    seedBacteria(this.ctx.device, this.bacteria.a, 1024, this.config.seed)
  }

  getTick():  number { return this.tick }
  getCount(): number { return this.count }
}
```

- [ ] **Step 2: Commit**

```bash
git add src/sim/scheduler.ts
git commit -m "feat: async GPU tick loop with all five passes"
```

---

## Task 9: Update PetriCanvas

**Files:** Modify `src/ui/PetriCanvas.tsx`

- [ ] **Step 1: Replace PetriCanvas.tsx**

```typescript
import { useEffect, useRef } from 'react'
import { createGpuContext } from '../sim/gpu-context'
import { createBacteriaBuffers } from '../sim/bacteria-buffer'
import { seedBacteria } from '../sim/seed'
import { Scheduler } from '../sim/scheduler'
import { PetriRenderer } from '../render/petri-renderer'
import { useSimStore } from '../state/store'

const INITIAL_COUNT = 1024

export function PetriCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const { setTick } = useSimStore()

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    let animId: number
    let destroyed = false

    async function init() {
      const ctx = await createGpuContext()
      if (destroyed) { ctx.device.destroy(); return }

      const bacteria = createBacteriaBuffers(ctx)
      seedBacteria(ctx.device, bacteria.a, INITIAL_COUNT, 42)

      const gpuCtx = canvas!.getContext('webgpu')!
      gpuCtx.configure({ device: ctx.device, format: ctx.format })

      const renderer = new PetriRenderer(ctx, bacteria, canvas!)
      await renderer.init()
      if (destroyed) { ctx.device.destroy(); return }

      const scheduler = new Scheduler(ctx, bacteria, { seed: 42, speed: 1, paused: false })
      await scheduler.init(INITIAL_COUNT)
      if (destroyed) { ctx.device.destroy(); return }

      let last = performance.now()
      function frame(now: number) {
        if (destroyed) return
        const dt = now - last; last = now
        const state = useSimStore.getState()
        scheduler.config.speed        = state.speed
        scheduler.config.paused       = state.paused
        scheduler.config.stressor     = state.params.stressorStrength
        scheduler.config.mutationRate = state.params.mutationRate
        scheduler.step(dt)
        setTick(scheduler.getTick())
        renderer.draw(scheduler.getCount() || INITIAL_COUNT)
        animId = requestAnimationFrame(frame)
      }
      animId = requestAnimationFrame(frame)
    }

    init().catch(console.error)
    return () => { destroyed = true; cancelAnimationFrame(animId) }
  }, [])

  return (
    <div style={{ flex: 1, minWidth: 0, position: 'relative' }}>
      <canvas ref={canvasRef} style={{ width: '100%', height: '100%', display: 'block' }} />
    </div>
  )
}
```

- [ ] **Step 2: Start dev server and verify bacteria move**

```bash
npm run dev
```

Open http://localhost:5173. Confirm:
- Coloured dots visible on the dark canvas
- Dots visibly drift each second (speed=1 → 1 tick/sec)
- Tick counter increments in right sidebar
- Pause button stops movement, resume restarts

- [ ] **Step 3: Commit**

```bash
git add src/ui/PetriCanvas.tsx
git commit -m "feat: wire PetriCanvas to async scheduler"
```

---

## Task 10: Stats Readback

**Files:** Replace `src/sim/stats.ts`

- [ ] **Step 1: Replace stats.ts**

```typescript
import { BACTERIA_STRIDE_F32, BACTERIA_STRIDE_BYTES } from './constants'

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
    const view = new Float32Array(this.readBuf.getMappedRange(0, copySize))

    const speedHist      = new Array<number>(HIST_BUCKETS).fill(0)
    const resistanceHist = new Array<number>(HIST_BUCKETS).fill(0)
    const metabolismHist = new Array<number>(HIST_BUCKETS).fill(0)
    let alive = 0

    for (let i = 0; i < sampleN; i++) {
      const base = i * BACTERIA_STRIDE_F32
      if (view[base + 3] === 0) continue
      alive++
      const speed      = Math.min(view[base + 6], 4294967295) >>> 0
      const resistance = Math.min(view[base + 7], 4294967295) >>> 0
      const metabolism = Math.min(view[base + 8], 4294967295) >>> 0
      speedHist[Math.floor(speed      / 0x100000000 * HIST_BUCKETS)]++
      resistanceHist[Math.floor(resistance / 0x100000000 * HIST_BUCKETS)]++
      metabolismHist[Math.floor(metabolism / 0x100000000 * HIST_BUCKETS)]++
    }

    this.readBuf.unmap()

    const diversity = alive > 0
      ? 1 - resistanceHist.reduce((s, v) => s + (v / alive) ** 2, 0)
      : 0

    return {
      tick,
      populationCount,
      traitHistograms: { speed: speedHist, resistance: resistanceHist, metabolism: metabolismHist },
      diversityIndex: diversity,
      dominantGenomeHash: 0,
    }
  }
}
```

- [ ] **Step 2: Run all tests**

```bash
npm test
```

Expected: all unit and shader tests pass.

- [ ] **Step 3: Verify histogram appears in sidebar**

With dev server running, set speed to 10× and wait ~10 seconds. The "Resistance distribution" histogram in the right sidebar should show bars.

- [ ] **Step 4: Commit**

```bash
git add src/sim/stats.ts
git commit -m "feat: stats readback — trait histograms every 60 ticks"
```

---

## Final Verification

- [ ] **Run all tests**

```bash
npm test
```

Expected: PASS

- [ ] **Visual check at http://localhost:5173**
  - Bacteria dots visible and drifting
  - Tick counter climbing
  - Pause/resume works
  - Speed slider changes pace
  - Histogram shows bars after ~60 ticks

- [ ] **Push**

```bash
git push
```
