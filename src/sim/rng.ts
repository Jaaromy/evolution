// src/sim/rng.ts — STUB if not created by Task 5 yet
export function rngForBacterium(seed: number, id: number, tick: number, stream: number): [number, number, number, number] {
  return [seed ^ id, tick ^ stream, 0, 0]  // not real Philox — stub only
}
