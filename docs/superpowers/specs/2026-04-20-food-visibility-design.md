# Food Depletion Visibility — Design Spec

**Bug:** #18 — food grid renders same color as empty dish; depleted areas indistinguishable from full.
**Date:** 2026-04-20

## Goal

Add a color gradient background layer to the petri renderer: full food = bright green, depleted = black. Intensity scales linearly with food level. Outside the circular dish stays black.

## Approach

Two-pass render per frame — food background first, bacteria on top — using the existing `foodBufA` GPU buffer directly in the render shader (no intermediate texture or copy).

## Architecture

### New: `FoodRenderer` (`src/render/food-renderer.ts`)

Owns a single render pipeline (`food.wgsl`) and draws a fullscreen quad. Bound resources:

- `@binding(0)`: `var<storage, read> array<u32>` — current food buffer (non-atomic read; same underlying `GPUBuffer` as compute passes use with `atomic<u32>`, safe because compute is done before render in the same submit)

No vertex buffer — vertex shader generates 2 triangles from `vertex_index` (0–5) covering NDC `[-1, 1]`.

### Modified: `PetriRenderer` (`src/render/petri-renderer.ts`)

- Owns a `FoodRenderer` instance
- `draw(count, foodBuf)` gains a `foodBuf: GPUBuffer` parameter
- Render encoding sequence (single `GPUCommandEncoder`):
  1. Food pass: `loadOp: 'clear'`, `clearValue: [0, 0, 0, 1]`
  2. Bacteria pass: `loadOp: 'load'` (preserves food layer)
- Single `device.queue.submit([enc.finish()])` — WebGPU serializes compute→render, no explicit barriers needed

### Modified: `Scheduler` (`src/sim/scheduler.ts`)

Exposes `get foodBuf(): GPUBuffer` returning `this.foodBufA` (current buffer after each tick swap). Caller passes it to `renderer.draw()`.

### New: `food.wgsl` (`src/render/shaders/food.wgsl`)

**Vertex:** Generate fullscreen quad from `vertex_index` (no buffer):

```wgsl
const pos = array<vec2<f32>, 6>(
  vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
  vec2(-1.0,  1.0), vec2(1.0, -1.0), vec2(1.0,  1.0),
);
```

Pass NDC coords as `@location(0)` to fragment.

**Fragment:**

1. Map NDC → sim coords: `sim_x = (ndc.x + 1.0) / 2.0 * 1024.0`, `sim_y = (1.0 - ndc.y) / 2.0 * 1024.0`
2. Dish mask: `if distance(sim, vec2(512.0)) > 512.0 → return black`
3. Read: `food[u32(sim_y) * 1024u + u32(sim_x)]`
4. Normalize: `level = f32(food_val) / 100_000.0`  (FOOD_INITIAL_PER_CELL = 100 * FOOD_SCALE)
5. Color: `mix(vec3(0.0), vec3(0.3, 0.9, 0.1), level)`

## Data Flow

```
scheduler.tick()
  → compute passes (move, consume, diffuse, reproduce, compact)
  → swap() → foodBufA = current
  → renderer.draw(count, this.foodBufA)
      enc = device.createCommandEncoder()
      → foodRenderer.encode(enc, foodBuf, view)   // loadOp: clear
      → bacteriaRenderer.encode(enc, count, view) // loadOp: load
      device.queue.submit([enc.finish()])
```

## Constants

Add to `src/sim/constants.ts`:

```ts
export const FOOD_INITIAL_PER_CELL = 100 * FOOD_SCALE  // already present
```

Shader hardcodes `100_000u` for the normalization divisor — must stay in sync with `FOOD_INITIAL_PER_CELL`. A comment in `food.wgsl` will note this dependency.

## Testing

- **Manual:** `npm run dev` — confirm green tint at sim start, fades as bacteria consume, returns to black when depleted.
- **Golden snapshot:** re-baseline `test/golden/` after implementation (food layer changes rendered output at tick 0).
- No shader parity test needed — pure visualization, no CPU reference required.

## Out of Scope

- Configurable color palette (hardcoded green for now)
- Food overlay opacity control
- Pipette tool integration (bug #16)
