# Food Visibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render a green-to-black background layer showing food density so depleted areas are visually distinct from full areas.

**Architecture:** Two render passes per frame in a single `GPUCommandEncoder` — food background (fullscreen quad, `loadOp: clear`) followed by bacteria points (`loadOp: load`). `FoodRenderer` owns the food pipeline; `PetriRenderer` owns `FoodRenderer` and sequences both passes.

**Tech Stack:** WebGPU, WGSL, TypeScript, React (PetriCanvas wiring only)

---

### Task 1: Expose `foodBuf` getter on Scheduler

**Files:**
- Modify: `src/sim/scheduler.ts:269-271`

- [ ] **Step 1: Write failing test**

Add to `test/unit/constants.test.ts` (it already exists and imports from constants — add a standalone scheduler getter test in a new file instead):

Create `test/unit/scheduler-food-buf.test.ts`:
```ts
import { describe, it, expect } from 'vitest'
import { Scheduler } from '../../src/sim/scheduler'

describe('Scheduler.foodBuf', () => {
  it('exposes foodBuf getter', () => {
    // Scheduler exists and has a foodBuf property (type-level check)
    expect(typeof Scheduler.prototype).toBe('object')
    const desc = Object.getOwnPropertyDescriptor(Scheduler.prototype, 'foodBuf')
    expect(desc).toBeDefined()
    expect(typeof desc!.get).toBe('function')
  })
})
```

- [ ] **Step 2: Run test to verify it fails**

```bash
npm run test:unit -- test/unit/scheduler-food-buf.test.ts
```

Expected: FAIL — `desc` is `undefined`

- [ ] **Step 3: Add getter to Scheduler**

In `src/sim/scheduler.ts`, after `getCount()` on line 270, add:

```ts
get foodBuf(): GPUBuffer { return this.foodBufA }
```

Full replacement of the `getTick`/`getCount` block at end of class:
```ts
  getTick():  number { return this.tick }
  getCount(): number { return this.count }
  get foodBuf(): GPUBuffer { return this.foodBufA }
}
```

- [ ] **Step 4: Run test to verify it passes**

```bash
npm run test:unit -- test/unit/scheduler-food-buf.test.ts
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sim/scheduler.ts test/unit/scheduler-food-buf.test.ts
git commit -m "feat: expose foodBuf getter on Scheduler"
```

---

### Task 2: Create `food.wgsl` shader

**Files:**
- Create: `src/render/shaders/food.wgsl`

No unit test — pure visualization shader, no CPU reference required.

- [ ] **Step 1: Create the shader file**

Create `src/render/shaders/food.wgsl`:
```wgsl
// food.wgsl — fullscreen food-density background
// Normalization divisor 100_000 = FOOD_INITIAL_PER_CELL (100 * FOOD_SCALE in constants.ts).
// If FOOD_INITIAL_PER_CELL changes, update this shader.

@group(0) @binding(0) var<storage, read> food: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0)       ndc: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VSOut {
  const pts = array<vec2<f32>, 6>(
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0),
    vec2(-1.0,  1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
  );
  var out: VSOut;
  out.pos = vec4<f32>(pts[vi], 0.0, 1.0);
  out.ndc = pts[vi];
  return out;
}

@fragment
fn fs_main(@location(0) ndc: vec2<f32>) -> @location(0) vec4<f32> {
  let sim_x = (ndc.x + 1.0) / 2.0 * 1024.0;
  let sim_y = (1.0 - ndc.y) / 2.0 * 1024.0;
  if distance(vec2<f32>(sim_x, sim_y), vec2<f32>(512.0, 512.0)) > 512.0 {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let ix = min(u32(sim_x), 1023u);
  let iy = min(u32(sim_y), 1023u);
  let food_val = food[iy * 1024u + ix];
  let level = f32(food_val) / 100_000.0;
  return vec4<f32>(mix(vec3<f32>(0.0), vec3<f32>(0.3, 0.9, 0.1), level), 1.0);
}
```

- [ ] **Step 2: Verify file exists and has no obvious typos**

```bash
ls src/render/shaders/
```

Expected: `food.wgsl  points.wgsl`

- [ ] **Step 3: Commit**

```bash
git add src/render/shaders/food.wgsl
git commit -m "feat: add food.wgsl fullscreen background shader"
```

---

### Task 3: Create `FoodRenderer` class

**Files:**
- Create: `src/render/food-renderer.ts`

- [ ] **Step 1: Write failing test**

Create `test/unit/food-renderer-init.test.ts`:
```ts
import { describe, it, expect } from 'vitest'
import { FoodRenderer } from '../../src/render/food-renderer'

describe('FoodRenderer', () => {
  it('has init and encode methods', () => {
    expect(typeof FoodRenderer.prototype.init).toBe('function')
    expect(typeof FoodRenderer.prototype.encode).toBe('function')
  })
})
```

- [ ] **Step 2: Run test to verify it fails**

```bash
npm run test:unit -- test/unit/food-renderer-init.test.ts
```

Expected: FAIL — module not found

- [ ] **Step 3: Create `FoodRenderer`**

Create `src/render/food-renderer.ts`:
```ts
import type { GpuContext } from '../sim/gpu-context'
import foodWgsl from './shaders/food.wgsl?raw'

export class FoodRenderer {
  private pipeline: GPURenderPipeline | null = null

  constructor(private ctx: GpuContext) {}

  async init(): Promise<void> {
    const module = this.ctx.device.createShaderModule({ code: foodWgsl })
    this.pipeline = await this.ctx.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex:   { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format: this.ctx.format }] },
      primitive: { topology: 'triangle-list' },
    })
  }

  encode(enc: GPUCommandEncoder, foodBuf: GPUBuffer, view: GPUTextureView): void {
    if (!this.pipeline) return
    const bindGroup = this.ctx.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: foodBuf } }],
    })
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    })
    pass.setPipeline(this.pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.draw(6)
    pass.end()
  }
}
```

- [ ] **Step 4: Run test to verify it passes**

```bash
npm run test:unit -- test/unit/food-renderer-init.test.ts
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/render/food-renderer.ts test/unit/food-renderer-init.test.ts
git commit -m "feat: add FoodRenderer class"
```

---

### Task 4: Update `PetriRenderer` — integrate `FoodRenderer`, update `draw` signature

**Files:**
- Modify: `src/render/petri-renderer.ts`

- [ ] **Step 1: Write failing test**

Create `test/unit/petri-renderer-draw-sig.test.ts`:
```ts
import { describe, it, expect } from 'vitest'
import { PetriRenderer } from '../../src/render/petri-renderer'

describe('PetriRenderer.draw', () => {
  it('accepts two arguments (count, foodBuf)', () => {
    expect(PetriRenderer.prototype.draw.length).toBe(2)
  })
})
```

- [ ] **Step 2: Run test to verify it fails**

```bash
npm run test:unit -- test/unit/petri-renderer-draw-sig.test.ts
```

Expected: FAIL — `draw.length` is 1

- [ ] **Step 3: Rewrite `petri-renderer.ts`**

Replace the entire contents of `src/render/petri-renderer.ts`:
```ts
import type { GpuContext } from '../sim/gpu-context'
import type { BacteriaBuffers } from '../sim/bacteria-buffer'
import { FoodRenderer } from './food-renderer'
import pointsWgsl from './shaders/points.wgsl?raw'

export class PetriRenderer {
  private pointsPipeline: GPURenderPipeline | null = null
  private uniformBuf: GPUBuffer
  private foodRenderer: FoodRenderer

  constructor(
    private ctx: GpuContext,
    private bacteria: BacteriaBuffers,
    private canvas: HTMLCanvasElement,
  ) {
    this.uniformBuf = ctx.device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    })
    this.foodRenderer = new FoodRenderer(ctx)
  }

  async init(): Promise<void> {
    const module = this.ctx.device.createShaderModule({ code: pointsWgsl })
    this.pointsPipeline = await this.ctx.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex:   { module, entryPoint: 'vs_main' },
      fragment: { module, entryPoint: 'fs_main', targets: [{ format: this.ctx.format }] },
      primitive: { topology: 'point-list' },
    })
    await this.foodRenderer.init()
  }

  draw(count: number, foodBuf: GPUBuffer): void {
    if (!this.pointsPipeline) return
    const gpuCtx = this.canvas.getContext('webgpu')!
    const view = gpuCtx.getCurrentTexture().createView()
    const enc = this.ctx.device.createCommandEncoder()

    this.foodRenderer.encode(enc, foodBuf, view)

    if (count > 0) {
      const bindGroup = this.ctx.device.createBindGroup({
        layout: this.pointsPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.bacteria.a } }],
      })
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }],
      })
      pass.setPipeline(this.pointsPipeline)
      pass.setBindGroup(0, bindGroup)
      pass.draw(count)
      pass.end()
    }

    this.ctx.device.queue.submit([enc.finish()])
  }
}
```

- [ ] **Step 4: Run test to verify it passes**

```bash
npm run test:unit -- test/unit/petri-renderer-draw-sig.test.ts
```

Expected: PASS

- [ ] **Step 5: Run all unit tests**

```bash
npm run test:unit
```

Expected: all pass (no regressions)

- [ ] **Step 6: Commit**

```bash
git add src/render/petri-renderer.ts test/unit/petri-renderer-draw-sig.test.ts
git commit -m "feat: integrate FoodRenderer into PetriRenderer, add foodBuf param to draw()"
```

---

### Task 5: Wire `foodBuf` through `PetriCanvas`

**Files:**
- Modify: `src/ui/PetriCanvas.tsx:50`

No new test — integration wiring; covered by manual verification.

- [ ] **Step 1: Update the `renderer.draw` call in `PetriCanvas.tsx`**

In `src/ui/PetriCanvas.tsx`, replace line 50:
```ts
        renderer.draw(scheduler.getCount() || INITIAL_BACTERIA_COUNT)
```
with:
```ts
        renderer.draw(scheduler.getCount() || INITIAL_BACTERIA_COUNT, scheduler.foodBuf)
```

- [ ] **Step 2: Run TypeScript check**

```bash
npx tsc --noEmit
```

Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add src/ui/PetriCanvas.tsx
git commit -m "feat: pass foodBuf to renderer.draw() in PetriCanvas"
```

---

### Task 6: Manual verification

**Files:** none

- [ ] **Step 1: Start dev server**

```bash
npm run dev
```

- [ ] **Step 2: Verify green food layer at startup**

Open the browser. The petri dish should show a bright green tint filling the circular dish area. Outside the circle is black.

- [ ] **Step 3: Verify depletion over time**

Let the simulation run for ~30 seconds. Areas with many bacteria should fade from green toward black as food is consumed.

- [ ] **Step 4: Verify bacteria render on top**

Bacteria (colored dots) should be visible on top of the green/black food layer, not obscured.

- [ ] **Step 5: Verify dish boundary**

The circular dish border should remain clean — no green bleeding outside the circle.

- [ ] **Step 6: Run full test suite**

```bash
npm test
```

Expected: all tests pass. The golden snapshot test checks CPU simulation genetics (not rendering) so no rebaseline is needed.

> **Note on golden snapshot:** The spec mentions rebaselining `test/golden/` but the golden test (`test/golden/snapshot.test.ts`) checks `simulateCPU` population genetics output — it does not snapshot rendered output. No rebaseline is required.

- [ ] **Step 7: Commit final**

```bash
git add -p
git commit -m "fix: food visibility — green gradient background layer (bug #18)"
```
