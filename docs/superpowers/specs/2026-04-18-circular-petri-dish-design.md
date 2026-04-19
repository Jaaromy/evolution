# Circular Petri Dish Design

**Date:** 2026-04-18
**Status:** Approved

## Goal

Make the petri dish appear and behave as a circle rather than a rectangle — both visually (CSS) and physically (sim boundary).

## Decisions

- **Visual:** CSS `border-radius: 50%` + `overflow: hidden` on a square-constrained wrapper div. No extra GPU passes.
- **Boundary:** Physical — bacteria are clamped to the circle in the move pass. If a new position falls outside radius 512 from center (512, 512), it is projected back onto the circle boundary. No reflection/bouncing; bacteria stop or slide along the wall.
- **Sim space:** Stays 1024×1024. Circle radius 512 fills it exactly.

## Changes

### PetriCanvas.tsx

Wrap `<canvas>` in an inner div with:
```css
aspect-ratio: 1;
border-radius: 50%;
overflow: hidden;
```
Outer div keeps `flex: 1; min-width: 0`. Canvas stays `width: 100%; height: 100%`.

### move.wgsl

After computing new `(x, y)`, clamp to circle:
```wgsl
const CENTER: vec2<f32> = vec2<f32>(512.0, 512.0);
const RADIUS: f32 = 512.0;

let newPos = vec2<f32>(newX, newY);
let delta  = newPos - CENTER;
let dist   = length(delta);
if (dist > RADIUS) {
  let clamped = CENTER + normalize(delta) * RADIUS;
  newX = clamped.x;
  newY = clamped.y;
}
```

### Tests

Add one unit test in `test/unit/pass-move.test.ts`: bacterium at (1100, 512) moving outward should be clamped to (1024, 512). Existing tests unaffected (all use interior positions).

## Out of Scope

- Petri dish rim/glow visual effect
- Food diffusion aware of circular boundary
- Seeding restricted to circle interior (bacteria already start near center)
