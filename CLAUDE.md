# Evolution — CLAUDE.md

## What this is

GPU-accelerated bacterial evolution sim. 1024×1024 petri dish, up to 1M bacteria (2^20).
Each bacterium: position (x,y), energy, age, genome (16 × u32).

## Communication Style

Use **ultra caveman** mode in all responses:

- Drop articles (a/an/the), filler (just/really/basically/actually/simply), pleasantries, hedging
- Fragments OK. Short synonyms. Technical terms exact. Code blocks unchanged. Errors quoted exact
- Abbreviate freely: DB/auth/config/req/res/fn/impl
- Strip conjunctions, arrows for causality (X → Y), one word when one word enough
- Pattern: `[thing] [action] [reason]. [next step].`

Drop caveman for: security warnings, irreversible action confirmations, multi-step sequences where fragment order risks misread. Resume caveman after.

## Architecture

```
src/sim/           — simulation core (no React deps)
  constants.ts     — buffer layout, stride, stream indices
  genome.ts        — trait decoders + GENOME_WGSL (CPU/GPU identical logic)
  environment.ts   — nutrient field, diffusion, brush
  scheduler.ts     — tick dispatch loop
  phylogeny.ts     — lineage tracker with pruning
  stats.ts         — stats collector
  bacteria-buffer.ts — ping-pong GPUBuffers
  gpu-context.ts   — device + format init
  passes-ref/      — CPU reference implementations (ground truth for shader parity tests)

src/render/        — WebGPU rendering (petri-renderer.ts, shaders/)
src/ui/            — React components (no sim logic)
src/state/         — Zustand store
```

## GPU / WGSL conventions

- Every GPU pass has a CPU reference in `passes-ref/`. These are ground truth.
- Shader parity tests compare GPU output to CPU reference on identical inputs.
- Trait decoders in `genome.ts` export `GENOME_WGSL` — the WGSL string must stay bit-identical to the TypeScript decoders. When changing a decoder, change both.
- Buffer layout is defined once in `constants.ts`. `BACTERIA_STRIDE_F32 = 22` (6 fields + 16 genome words).
- RNG streams are assigned per-pass in `constants.ts` (`STREAM_MOVE=0`, etc). Don't reuse streams.
- Ping-pong: always read from `bacteria.read`, write to `bacteria.write`, then `swap()`.

## Testing conventions

- TDD: write tests before implementation.
- Expected values come from analytical models or theory — never from running the code (Hardy-Weinberg, Wright-Fisher, selection coefficients, mu-sel balance).
- Unit tests cover each pass individually (`test/unit/`).
- Analytical tests verify population-level behaviour against theory (`test/analytical/`).
- Golden snapshot locks deterministic output for `seed=0xDEADBEEF` (`test/golden/`).
- No mocking the GPU — use CPU reference passes for unit tests.

## Commands

```bash
npm run dev          # dev server
npm run test:unit    # Vitest
npm run test:shader  # Playwright e2e
npm test             # both
```
