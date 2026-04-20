# Food Model — Spatial Grid Design

## Overview

Replace the per-bacterium `food_reserve` (slot 22) with a 1024×1024 GPU storage buffer.
Food exists independently of bacteria, diffuses spatially, and is consumed atomically by bacteria
at their current cell. The dish is finite — no replenishment. Food can be added later via a
pipette tool (bug 16).

## Food Grid

- Two `GPUBuffer`s: `foodBufA` / `foodBufB`, each 1024×1024 `u32` = 4MB each
- Fixed-point scale: `FOOD_SCALE = 1000` (1000 raw units = 1.0 food unit)
- Initial value: `100 * FOOD_SCALE = 100_000` raw units per cell **within the circular dish only** (corner cells initialised to 0)
- Cell index from bacterium position: `floor(x) + floor(y) * 1024`
- Ping-pong pattern mirrors existing bacteria buffers

**Circular boundary mask:**
The dish is circular (center 512,512 radius 512). The 1024×1024 square grid contains ~21.5%
corner cells that bacteria never occupy. Without masking, diffusion would leak food out of the
dish into these corners. The diffuse pass zeroes any cell where `(x−512)²+(y−512)² > 512²`
instead of diffusing, preventing food loss and keeping the grid consistent with the circular
dish boundary.

## Bacteria Buffer Change

Remove `food_reserve` from bacterium layout:

```
Before: x, y, energy, alive, id, parent_id, genome[16], food_reserve  STRIDE = 23
After:  x, y, energy, alive, id, parent_id, genome[16]                STRIDE = 22
```

- `constants.ts`: `BACTERIA_STRIDE_F32 = 22`, remove slot 22 comment
- All 5 WGSL shaders: update `const STRIDE: u32 = 23u` → `22u`
- `passes-ref/consume.ts`: accept `foodGrid: Uint32Array` param, remove `bacterium[22]` read

## GPU Passes

### New: Food Diffuse Pass

- Files: `src/sim/passes/food-diffuse.wgsl`, `src/sim/passes/food-diffuse-pass.ts`
- Bindings: `food_in: array<u32>` (read), `food_out: array<u32>` (read_write), uniforms (width, height, alpha)
- Algorithm: 5-point stencil in fixed-point integer arithmetic, conserves total food within dish
- Boundary: cells outside `(x−512)²+(y−512)² > 512²` are zeroed and skipped — no diffusion into corners
- Constant: `FOOD_DIFFUSE_ALPHA = 0.1` in `constants.ts`
- Dispatch: `ceil(1024 * 1024 / 64)` = 16384 workgroups

### Modified: Consume Pass

- Add binding: `food: array<atomic<u32>>`
- Remove slot 22 read/write
- CAS loop per bacterium: compute cell, consume `min(desired_raw, available)` without underflow
- `consume-pass.ts`: add `foodBuf: GPUBuffer` parameter to `run()`

### CPU Reference

- `passes-ref/consume.ts`: signature `consumePass(bacterium, foodGrid: Uint32Array)`
- Single-threaded: plain integer subtract (no CAS needed)

## Scheduler Wiring

**Buffers added:**
- `foodBufA`, `foodBufB`: 1024×1024 `u32`, initialized to `100_000` per cell
- `foodDiffuseUniformsBuf`: width, height, alpha
- Remove old unused `foodBuf` (MAX_BACTERIA float array)

**New pass:** `diffusePass = new FoodDiffusePass()`

**Tick order:**
1. `diffusePass.run(enc, foodBufA, foodBufB, diffuseUniformsBuf)`
2. `movePass.run(...)`
3. `consumePass.run(..., foodBufB)`
4. `stressPass.run(...)`
5. `reproducePass.run(...)`
6. `compactPass.run(...)`
7. Swap bacteria buffers; swap `foodBufA ↔ foodBufB`

**Pipette stub (wired in future — bug 16):**
```ts
addFood(cx: number, cy: number, radius: number, amount: number): void {
  // writeBuffer patch on foodBufA cells within radius
}
```

## Memory Budget

| Buffer | Size |
|--------|------|
| Bacteria A+B (stride 22) | ~176MB |
| Food grid A+B | 8MB |
| Misc (staging, uniforms) | ~1MB |
| **Total** | **~185MB** |

Net change vs before: **−4MB** (stride reduction saves 8MB, food grid adds 8MB, old foodBuf −4MB).

## Testing

**Unit (`test/unit/`):**
- `food-diffuse.test.ts`: uniform grid stays uniform; total food conserved after diffusion; corner cells (outside dish radius) remain 0 after diffusion
- `consume.test.ts`: updated to pass food grid; bacterium starves when cell empty; two bacteria same cell consume ≤ available total

**Analytical (`test/analytical/`):**
- `food-depletion.test.ts`: N bacteria with known consumption rate deplete food within expected tick range

**Golden (`test/golden/`):**
- Re-baseline `seed=0xDEADBEEF` — layout changed, expected
