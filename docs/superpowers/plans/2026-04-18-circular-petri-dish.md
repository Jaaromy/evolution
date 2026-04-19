# Circular Petri Dish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the petri dish visually circular and physically constrain bacteria to a circular boundary (radius 512, center 512,512).

**Architecture:** Two changes in tandem — the CPU reference pass and GPU shader both replace the rectangular `clamp()` with a circle-projection, and PetriCanvas wraps the canvas in a square div with `border-radius: 50%`. TDD: update CPU reference + tests first, then shader.

**Tech Stack:** TypeScript, WGSL, Vitest (unit tests), Playwright (shader tests), React (layout)

---

## File Map

| File | Action |
|------|--------|
| `src/sim/passes-ref/move.ts` | Replace rectangular clamp with circle projection |
| `src/sim/passes/move.wgsl` | Replace rectangular clamp with circle projection |
| `test/unit/pass-move.test.ts` | Update bounds test + add circle-boundary test |
| `src/ui/PetriCanvas.tsx` | Wrap canvas in square circular container |

---

## Task 1: Update CPU reference + tests

**Files:**
- Modify: `src/sim/passes-ref/move.ts`
- Modify: `test/unit/pass-move.test.ts`

- [ ] **Step 1: Add circle boundary test**

Add this test to `test/unit/pass-move.test.ts`, after the existing `'position is clamped to sim bounds'` test:

```typescript
it('bacterium outside circle is projected onto circle boundary', () => {
  // Place bacterium directly right of center, well beyond radius 512
  const bac = makeBacterium(1100, 512, 0xFFFFFFFF)
  const result = movePass(bac, { seed: 1, id: 0, tick: 0 })
  const dx = result[0] - 512
  const dy = result[1] - 512
  const dist = Math.sqrt(dx * dx + dy * dy)
  // Must be at or inside circle boundary
  expect(dist).toBeLessThanOrEqual(512 + 1e-4)
})

it('all positions stay within circular boundary', () => {
  const bac = makeBacterium(512, 512, 0xFFFFFFFF)
  for (let id = 0; id < 100; id++) {
    const result = movePass(bac, { seed: 42, id, tick: 0 })
    const dx = result[0] - 512
    const dy = result[1] - 512
    const dist = Math.sqrt(dx * dx + dy * dy)
    expect(dist).toBeLessThanOrEqual(512 + 1e-4)
  }
})
```

Also update the existing `'position is clamped to sim bounds'` test to check circular bounds instead of rectangular:

```typescript
it('position is clamped to circular boundary', () => {
  const bac = makeBacterium(510, 510, 0xFFFFFFFF)
  for (let id = 0; id < 50; id++) {
    const result = movePass(bac, { seed: 7, id, tick: 0 })
    const dx = result[0] - 512
    const dy = result[1] - 512
    const dist = Math.sqrt(dx * dx + dy * dy)
    expect(dist).toBeLessThanOrEqual(512 + 1e-4)
  }
})
```

- [ ] **Step 2: Run tests — expect failures**

```bash
npm run test:unit -- --reporter=verbose 2>&1 | grep -E "pass|fail|FAIL|PASS|Error"
```

Expected: new circle-boundary tests FAIL (CPU reference still uses rectangular clamp).

- [ ] **Step 3: Update CPU reference move.ts**

Replace `src/sim/passes-ref/move.ts` with:

```typescript
import { rngForBacterium } from '../rng'
import { STREAM_MOVE } from '../constants'
import { traitSpeed } from '../genome'

const MAX_SPEED    = 2.0
const DISH_CENTER_X = 512
const DISH_CENTER_Y = 512
const DISH_RADIUS   = 512

interface RngCtx { seed: number; id: number; tick: number }

export function movePass(bacterium: Float32Array, ctx: RngCtx): Float32Array {
  const result = new Float32Array(bacterium)
  if (result[3] === 0) return result

  const speedGene = bacterium[6]
  const speed = traitSpeed(speedGene) * MAX_SPEED
  if (speed === 0) return result

  const rng = rngForBacterium(ctx.seed, ctx.id, ctx.tick, STREAM_MOVE)
  const angle = (rng[0] / 0xFFFFFFFF) * 2 * Math.PI

  let newX = bacterium[0] + Math.cos(angle) * speed
  let newY = bacterium[1] + Math.sin(angle) * speed

  const dx   = newX - DISH_CENTER_X
  const dy   = newY - DISH_CENTER_Y
  const dist = Math.sqrt(dx * dx + dy * dy)
  if (dist > DISH_RADIUS) {
    newX = DISH_CENTER_X + (dx / dist) * DISH_RADIUS
    newY = DISH_CENTER_Y + (dy / dist) * DISH_RADIUS
  }

  result[0] = newX
  result[1] = newY
  return result
}
```

- [ ] **Step 4: Run unit tests — expect all pass**

```bash
npm run test:unit
```

Expected: all 17 test files pass.

- [ ] **Step 5: Commit**

```bash
git add src/sim/passes-ref/move.ts test/unit/pass-move.test.ts
git commit -m "feat: circular boundary in move CPU reference + tests"
```

---

## Task 2: Update move.wgsl

**Files:**
- Modify: `src/sim/passes/move.wgsl`

- [ ] **Step 1: Update move.wgsl**

Replace the final two lines in `main()` (the `clamp` calls) and add the dish constants. The full updated `main()` function body — replace everything from `const STRIDE` to end of file with:

```wgsl
const STRIDE:    u32 = 22u;
const MAX_SPEED: f32 = 2.0;
const PI:        f32 = 3.14159265358979323846;

const DISH_CENTER: vec2<f32> = vec2<f32>(512.0, 512.0);
const DISH_RADIUS: f32       = 512.0;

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

  let speedGene = u32(bac_in[base + 6u]);
  let speed = traitSpeed(speedGene) * MAX_SPEED;
  if (speed == 0.0) { return; }

  let rng   = rngForBacterium(uniforms.seed, idx, uniforms.tick, 0u);
  let angle = (f32(rng.x) / f32(0xFFFFFFFFu)) * 2.0 * PI;

  let newPos = vec2<f32>(
    bac_in[base + 0u] + cos(angle) * speed,
    bac_in[base + 1u] + sin(angle) * speed,
  );
  let delta = newPos - DISH_CENTER;
  let dist  = length(delta);
  if (dist > DISH_RADIUS) {
    let clamped = DISH_CENTER + normalize(delta) * DISH_RADIUS;
    bac_out[base + 0u] = clamped.x;
    bac_out[base + 1u] = clamped.y;
  } else {
    bac_out[base + 0u] = newPos.x;
    bac_out[base + 1u] = newPos.y;
  }
}
```

- [ ] **Step 2: Run shader tests**

```bash
npm run test:shader -- --grep "move pass"
```

Expected: all move pass tests pass (including analytically-derived position test — center bacterium stays well within radius 512).

- [ ] **Step 3: Run all tests**

```bash
npm test
```

Expected: all unit and shader tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/sim/passes/move.wgsl
git commit -m "feat: circular boundary clamp in move.wgsl"
```

---

## Task 3: Circular canvas layout

**Files:**
- Modify: `src/ui/PetriCanvas.tsx`

- [ ] **Step 1: Update PetriCanvas.tsx return statement**

Replace the `return (...)` block in `PetriCanvas.tsx` with:

```tsx
return (
  <div style={{ flex: 1, minWidth: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
    <div style={{
      width: 'min(100%, 100vh)',
      aspectRatio: '1',
      borderRadius: '50%',
      overflow: 'hidden',
    }}>
      <canvas ref={canvasRef} style={{ width: '100%', height: '100%', display: 'block' }} />
    </div>
  </div>
)
```

`min(100%, 100vh)` picks the smaller of the available width and viewport height, ensuring the circle fits without overflow in both portrait and landscape.

- [ ] **Step 2: Start dev server and verify**

```bash
npm run dev
```

Open http://localhost:5173. Confirm:
- Canvas appears as a circle (no corners visible)
- Bacteria move and stay inside the circle
- No bacteria visible outside the circle boundary
- Sidebar remains at fixed 320px width, unaffected

- [ ] **Step 3: Commit**

```bash
git add src/ui/PetriCanvas.tsx
git commit -m "feat: circular petri dish — square canvas with border-radius 50%"
```

---

## Final Verification

- [ ] Run all tests:

```bash
npm test
```

Expected: all tests pass.

- [ ] Visual check: bacteria drift within the circular dish, none escape the boundary.

- [ ] Push:

```bash
git push
```
