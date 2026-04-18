# GPU Compute Passes — Design Spec
Date: 2026-04-18

## Goal

Wire the five simulation passes (move, consume, stress, reproduce, compact) as real GPU compute shaders so bacteria visibly move and evolve. Add stats readback and scheduler reset.

## Scope

- 5 WGSL shaders in `src/sim/passes/`
- 5 TypeScript dispatcher wrappers
- Scheduler wiring (`runTick`, `reset`)
- Stats CPU readback
- Scheduler reset (`seedBacteria` call)
- UI panels already wired to store — no changes needed there

Out of scope: spatial food texture, GPU diffusion, GPU stream compaction (prefix sum), phylogeny integration.

## Architecture

```
src/sim/passes/
  move.wgsl        + move-pass.ts
  consume.wgsl     + consume-pass.ts
  stress.wgsl      + stress-pass.ts
  reproduce.wgsl   + reproduce-pass.ts
  compact.wgsl     + compact-pass.ts
```

Each dispatcher exposes:
- `init(device: GPUDevice): Promise<void>` — creates pipeline once
- `run(enc: GPUCommandEncoder, bacteria: BacteriaBuffers, uniforms: GPUBuffer, extras...): void` — encodes dispatch

Scheduler owns all dispatchers, initialises them in `init()`, calls them in `runTick()`.

## Hybrid Strategy

Move/consume/stress/reproduce run on GPU. Reproduce writes birth events to a staging buffer. CPU reads birth events, appends children, writes back. Compact runs on GPU.

This avoids GPU stream compaction complexity. At `speed=1` the stall is invisible.

## Tick Sequence

```
1. writeBuffer(uniformsBuf, [seed, tick, count, stressor_bits])
2. clearBuffer(birthCountBuf)
3. GPU dispatch: move    (reads bacteria.a → writes bacteria.b)
4. GPU dispatch: consume (reads bacteria.b → writes bacteria.b in-place)
5. GPU dispatch: stress  (reads bacteria.b → writes bacteria.b in-place)
6. GPU dispatch: reproduce (reads bacteria.b → writes bacteria.b in-place for parents;
                             atomically appends birth events to birthEventsBuf)
7. copyBufferToBuffer(birthCountBuf → birthCountStaging)
8. copyBufferToBuffer(birthEventsBuf → birthEventsStaging)
9. queue.submit()
10. CPU: await birthCountStaging.mapAsync → read childCount; unmap
11. CPU: await birthEventsStaging.mapAsync → for each birth event [0..childCount):
        assign child.id = count + i; device.queue.writeBuffer(bacteria.b, (count+i)*stride, childData)
    count += childCount
12. clearBuffer(countBuffer)
13. GPU dispatch: compact (reads bacteria.b[0..count) → atomicAdd to countBuffer;
                           writes alive entries to bacteria.a)
14. copyBufferToBuffer(countBuffer → countStaging)
15. queue.submit()
16. CPU: await countStaging.mapAsync → read newCount; count = newCount; unmap
17. bacteria.swap()
```

## Buffers

**Uniforms** (`u32[4]`, UNIFORM | COPY_DST): `[seed, tick, count, stressor_bits]`
Written via `writeBuffer` before each tick.

**birthCount** (`u32[1]`, STORAGE | COPY_SRC | COPY_DST): atomic counter cleared to 0
before reproduce dispatch. Reproduce shader atomically increments it.

**birthEvents** (resize existing): layout per entry = full bacterium struct
(`BACTERIA_STRIDE_F32 = 22` f32 = 88 bytes): `[x, y, energy, alive, id, parent_id, genome[0..15]]`.
Existing buffer is 1024×16=16384 bytes — too small. Resize to `1024 × BACTERIA_STRIDE_BYTES` (90112 bytes).

**birthCountStaging** (`u32[1]`, MAP_READ | COPY_DST): readback staging for birth count.

**birthEventsStaging** (MAP_READ | COPY_DST, `1024 × BACTERIA_STRIDE_BYTES`):
readback staging for birth events.

**countStaging** (`u32[1]`, MAP_READ | COPY_DST): readback staging for post-compact count.

## Shaders

All shaders: `@compute @workgroup_size(64)`, dispatched with `ceil(count / 64)` workgroups.
All include `PHILOX_WGSL` and `GENOME_WGSL` constants.

### move.wgsl
- Reads `bacteria_in[i]` (bacteria.a), writes `bacteria_out[i]` (bacteria.b)
- Dead → copy unchanged
- `speed = traitSpeed(genome[GENE_SPEED]) * 2.0`
- `rng = rngForBacterium(seed, i, tick, STREAM_MOVE)`
- `angle = f32(rng.x) / 4294967295.0 * 2π`
- `newX = clamp(x + cos(angle)*speed, 0, 1024)`
- `newY = clamp(y + sin(angle)*speed, 0, 1024)`

### consume.wgsl
- Reads and writes `bacteria_inout[i]` (bacteria.b, in-place)
- Dead → skip
- `metabolism = traitMetabolism(genome[GENE_METABOLISM])`
- `consumed = BASE_CONSUME_RATE * metabolism` (food always 1.0)
- `energy += consumed * ENERGY_PER_FOOD`

### stress.wgsl
- Reads and writes `bacteria_inout[i]` (bacteria.b, in-place)
- Dead → skip
- Hill death function: `pDeath = (s^2 / (K^2 + s^2)) * (1 - resistance)` where `K=0.3, N=2`
- `threshold = u32(round(pDeath * 4294967295.0))`
- `rng = rngForBacterium(seed, i, tick, STREAM_DEATH)`
- If `rng.x < threshold`: set `alive=0, energy=0`

### reproduce.wgsl
- Reads and writes `bacteria_inout[i]` (bacteria.b, in-place)
- Dead → skip
- `threshold = traitReproduction(genome[GENE_REPRODUCTION]) * BASE_THRESHOLD` (200)
- If `energy < threshold` → skip
- `parent.energy /= 2`
- `slot = atomicAdd(birthCount, 1u)` — skip if `slot >= 1024`
- Write full child bacterium to `birth_events[slot]`: copy parent position, half energy,
  alive=1, id=0 (reassigned CPU-side), mutated genome

### compact.wgsl
- Reads `bacteria_in` (bacteria.b), writes `bacteria_out` (bacteria.a)
- For each live bacterium: `slot = atomicAdd(outCount, 1u)`, write to `bacteria_out[slot]`
- Dead entries are dropped
- `outCount` becomes the new `countBuffer` value

## Stats Readback

`StatsCollector.requestSnapshot(tick)`:
1. Copy first 64 entries of `bacteria.a` to `bacteria.read` (already exists, 64-entry MAP_READ buffer)
2. `mapAsync` → scan: count alive, bin `genome[GENE_RESISTANCE]` / `genome[GENE_SPEED]` /
   `genome[GENE_METABOLISM]` into 16 buckets each
3. Return `SimStats` with approximate values (64-sample)

Called from scheduler every 60 ticks.

## Scheduler Changes

**`runTick()`**: replace TODO comment with dispatch sequence above.

**`reset(seed?)`**: call `seedBacteria(ctx.device, bacteria.a, 1024, newSeed)` and reset count to 1024.

**`init()`**: new async method — creates uniformsBuf, birthCountBuf, birthCountStaging,
birthEventsStaging, countStaging; calls `dispatcher.init()` for each pass.

**`runTick()`** becomes `async runTick(): Promise<void>` to accommodate `mapAsync` calls.

## Food

Uniform `foodAtCell = 1.0` — no texture. Consume shader hardcodes this constant.
Spatial food is a follow-on task.

## Testing

Existing `test/shader/*.spec.ts` test GPU vs CPU reference parity for all 5 passes.

**Move test addition**: one analytically-grounded position check.
- Precompute Philox4x32 output for `ctr=(0,7,0,0)`, `key=(12345,0)` → hardcode `rng[0]`
- Derive `angle = rng[0] / 4294967295.0 * 2π`, compute exact expected `newX`, `newY`
- Assert GPU output matches hardcoded expected position (tolerance `1e-4`)
- This check is independent of the CPU reference function

**Run**: `npm run test:shader`
