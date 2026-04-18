# README + CLAUDE.md Design

**Date:** 2026-04-18  
**Project:** evolution  
**Scope:** Replace default Vite README; create project CLAUDE.md

## Context

README is still the default Vite template. No CLAUDE.md exists. This is a personal/portfolio project.

## Approach

Technical narrative (option B): README tells the interesting story, CLAUDE.md provides architecture + conventions for AI-assisted development.

---

## README

```markdown
# Evolution

Real-time bacterial evolution simulator running up to 1 million organisms on the GPU.

## What makes it interesting
- WebGPU compute passes (move/consume/stress/reproduce/compact) run entirely on GPU
- Each bacterium carries a 16-gene genome encoding speed, resistance, metabolism, reproduction
- Mutation, selection, and drift verified against Wright-Fisher theory and Hardy-Weinberg equilibrium

## Architecture
Sim loop (rAF) → Scheduler → GPU passes → BacteriaBuffers (ping-pong)
                                        ↘ PetriRenderer (WebGPU point renderer)
Zustand store ← stats collector ← phylogeny tracker

## Quick start
npm install
npm run dev          # Vite dev server
npm run test:unit    # Vitest unit + analytical tests
npm run test:shader  # Playwright e2e

## Stack
React 18 · TypeScript · Vite · WebGPU · Zustand · D3 · Vitest · Playwright
```

---

## CLAUDE.md

```markdown
# Evolution — CLAUDE.md

## What this is
GPU-accelerated bacterial evolution sim. 1024×1024 petri dish, up to 1M bacteria (2^20).
Each bacterium: position (x,y), energy, age, genome (16 × u32).

## Architecture

src/sim/          — simulation core (no React deps)
  constants.ts    — buffer layout, stride, stream indices
  genome.ts       — trait decoders + GENOME_WGSL (CPU/GPU identical logic)
  environment.ts  — nutrient field, diffusion, brush
  scheduler.ts    — tick dispatch loop
  phylogeny.ts    — lineage tracker with pruning
  stats.ts        — stats collector
  bacteria-buffer.ts — ping-pong GPUBuffers
  gpu-context.ts  — device + format init
  passes-ref/     — CPU reference implementations (ground truth for shader parity tests)

src/render/       — WebGPU rendering (petri-renderer.ts, shaders/)
src/ui/           — React components (no sim logic)
src/state/        — Zustand store

## GPU / WGSL conventions
- Every GPU pass has a CPU reference in passes-ref/. These are ground truth.
- Shader parity tests compare GPU output to CPU reference on identical inputs.
- Trait decoders in genome.ts export GENOME_WGSL — the WGSL string must stay
  bit-identical to the TypeScript decoders. When changing a decoder, change both.
- Buffer layout is defined once in constants.ts. BACTERIA_STRIDE_F32 = 22 (6 fields + 16 genome words).
- RNG streams are assigned per-pass in constants.ts (STREAM_MOVE=0, etc). Don't reuse streams.
- Ping-pong: always read from bacteria.read, write to bacteria.write, then swap().

## Testing conventions
- TDD: write tests before implementation.
- Expected values come from analytical models or theory — never from running the code.
  (Hardy-Weinberg, Wright-Fisher, selection coefficients, mu-sel balance)
- Unit tests cover each pass individually (test/unit/).
- Analytical tests verify population-level behaviour against theory (test/analytical/).
- Golden snapshot locks deterministic output for seed=0xDEADBEEF (test/golden/).
- No mocking the GPU — use CPU reference passes for unit tests.

## Commands
npm run dev          # dev server
npm run test:unit    # Vitest
npm run test:shader  # Playwright e2e
npm test             # both
```
