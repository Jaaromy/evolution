# New Button — Restart Sim with Random Seed

## Goal

Add a "New" button to the TimeBar that restarts the simulation with a freshly generated random seed.

## Approach

Store-signal pattern (Approach A): a `restartKey` counter in the Zustand store acts as a trigger. PetriCanvas lists it as a `useEffect` dependency so the full GPU init/teardown cycle re-runs when it changes. The new seed is stored alongside so PetriCanvas can use it.

## Changes

### `src/state/store.ts`
- Add `restartKey: number` (starts at 0) and `restartSeed: number` (starts at 42)
- Add `restart(seed: number)` action: increments `restartKey`, sets `restartSeed`

### `src/ui/PetriCanvas.tsx`
- Read `restartKey` and `restartSeed` from store
- Add both to `useEffect` dependency array
- Replace hardcoded `42` with `restartSeed` in `seedBacteria` and `Scheduler` constructor

### `src/ui/TimeBar.tsx`
- Add "New" button next to play/pause
- On click: `restart(Math.random() * 0xFFFFFFFF | 0)`
- Add label + help text entry in `help-text.ts`

## Behaviour

- Clicking "New" tears down existing GPU resources (existing cleanup path), reinitialises buffers, seeds bacteria with new random seed, resets tick to 0.
- Sim resumes running immediately (not paused) after restart.
- Seed is not displayed (save/load seeds is out of scope).

## Out of scope

Saved seed list, seed input field, seed display — deferred to future work.
