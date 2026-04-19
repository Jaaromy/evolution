# Phylogeny Panel Design

**Date:** 2026-04-19
**Status:** Approved

## Goal

Wire the existing `PhylogenyTracker` to live GPU birth data and render a pruned dendrogram in the Phylogeny panel, replacing the current placeholder. Lineage branches are colored by a user-selected genome trait.

---

## Architecture

### Data flow

```
reproduce.wgsl
  → birthEventsBuf (GPU, 16KB)
  → birthEventsStaging (GPU, MAP_READ)
  → Scheduler.addBirthBatch()
  → PhylogenyTracker (CPU, internal Map)
  → getTree() → Record<number, PhylogenyNode>
  → useSimStore.setPhylogeny()  [every 60 ticks]
  → PhylogenyPanel (canvas render)
```

---

## GPU Layer

### reproduce.wgsl

Add a 5th binding:

```wgsl
@group(0) @binding(4) var<storage, read_write> birth_events: array<u32>;
```

Each child that claims slot `s` writes 6 u32s at offset `(s - count) * 6`:

```
[parentId, childId, speedGene, resistanceGene, metabolismGene, reproductionGene]
```

Index is derived from the existing atomic counter result — no extra atomic needed.

### New GPU buffers

Both can live in `scheduler.ts`:

| Buffer | Size | Usage |
|--------|------|-------|
| `birthEventsBuf` | 1024 × 6 × 4 = 24KB | `STORAGE \| COPY_SRC` |
| `birthEventsStaging` | 24KB | `MAP_READ \| COPY_DST` |
| `birthCountStaging` | 4 bytes | `MAP_READ \| COPY_DST` (reuses existing `counterBuf`) |

### Command encoder sequence (updated)

```
writeBuffer(counterBuf, [count])           // reproduce counter init
reproduce dispatch
copyBufferToBuffer(counterBuf → birthCountStaging, 4B)   // capture childCount BEFORE clear
clearBuffer(counterBuf)                    // reset for compact
compact dispatch
copyBufferToBuffer(counterBuf → countStaging, 4B)
copyBufferToBuffer(birthEventsBuf → birthEventsStaging, 24KB)
submit
Promise.all([countStaging.mapAsync, birthCountStaging.mapAsync, birthEventsStaging.mapAsync])
```

`childCount = birthCountStaging.value - count`

One GPU round-trip. Three reads in parallel.

---

## PhylogenyTracker (`src/sim/phylogeny.ts`)

### Updated types

```ts
interface BirthEvent {
  parentId: number
  childId: number
  tick: number
  genes: [number, number, number, number]  // speed, resistance, metabolism, reproduction
}

export interface PhylogenyNode {
  id: number
  parentId: number
  tick: number
  genes: [number, number, number, number]
  children: number[]
}
```

### New method: addBirthBatch

```ts
addBirthBatch(data: Uint32Array, count: number): void
```

Reads flat `[parentId, childId, speed, resistance, metabolism, reproduction, ...]` × count directly from the mapped staging buffer. Zero allocation per event.

### Updated prune() — mixed strategy

With `maxLeaves = 64`:

1. Collect all current leaves
2. Sort by tick ascending → take oldest 32
3. Sort by tick descending → take most recent 32
4. Deduplicate, walk ancestors of all kept leaves
5. Delete everything else

Preserves deep evolutionary history (old stable lineages) alongside current activity (recent births). Both halves are independently meaningful.

### Updated getTree()

```ts
getTree(): Record<number, PhylogenyNode> {
  return Object.fromEntries(this.nodes)
}
```

Returns a fully JSON-serializable plain object. Tracker keeps `Map` internally for O(1) lookups.

---

## Scheduler (`src/sim/scheduler.ts`)

- Owns `PhylogenyTracker` instance (`maxLeaves: 64`)
- After `Promise.all` resolves each tick: extract birth events from staging, call `tracker.addBirthBatch()`
- Every 60 ticks: `useSimStore.getState().setPhylogeny(tracker.getTree())`

---

## State (`src/state/store.ts`)

Add one field:

```ts
phylogeny: Record<number, PhylogenyNode> | null   // null until first 60-tick snapshot
setPhylogeny(tree: Record<number, PhylogenyNode>): void
```

Fully serializable — safe for Zustand devtools and future persistence.

---

## PhylogenyPanel (`src/ui/PhylogenyPanel.tsx`)

### Layout

Canvas element (full panel width, 200px height). Layout computed on each store snapshot:

1. Collect all leaves (nodes with `children.length === 0`), max 64
2. Assign Y slot per leaf (evenly spaced across canvas height)
3. Walk each leaf's ancestors: internal node Y = average of its children's Y
4. X = `(node.tick / maxTick) * canvasWidth`

### Render

- Horizontal segment per node: from parent's X to own X, at node's Y
- Vertical connector at fork point between siblings
- Segment color: `genes[selectedTrait] / 0xFFFFFFFF → hue` (green = 0, red = 1)
- All layout + draw O(n), n ≤ ~128 nodes

No SVG — canvas avoids DOM node explosion.

### Trait selector

Small `<select>` in panel header, pure React state (no store):

```
Speed | Resistance | Metabolism | Reproduction
```

Maps to `genes[0]` through `genes[3]`.

---

## Tests (`test/unit/phylogeny.test.ts`)

Update all `addBirth` calls: replace `genomeHash: number` with `genes: [number, number, number, number]`.

Add prune test for mixed strategy: verify that after adding 10 leaves spanning a wide tick range, both the oldest and most recent leaves are retained after pruning to `maxLeaves: 4`.

---

## File Map

| File | Change |
|------|--------|
| `src/sim/passes/reproduce.wgsl` | Add binding 4 (birth events), write 6 u32s per child |
| `src/sim/scheduler.ts` | Own tracker, copy birth events buffer, `addBirthBatch`, `setPhylogeny` every 60 ticks |
| `src/sim/phylogeny.ts` | `genes[4]` replaces `genomeHash`, mixed prune, `addBirthBatch`, serializable `getTree()` |
| `src/state/store.ts` | Add `phylogeny` field + `setPhylogeny` |
| `src/ui/PhylogenyPanel.tsx` | Canvas dendrogram + trait `<select>` |
| `test/unit/phylogeny.test.ts` | Update schema, add mixed-prune test |
