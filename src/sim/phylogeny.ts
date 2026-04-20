interface BirthEvent {
  parentId: number
  childId: number
  tick: number
  genes: [number, number, number, number]
}

export interface PhylogenyNode {
  id: number
  parentId: number
  tick: number
  genes: [number, number, number, number]
  children: number[]
}

export class PhylogenyTracker {
  private nodes = new Map<number, PhylogenyNode>()
  private maxLeaves: number

  constructor(opts: { maxLeaves: number }) {
    this.maxLeaves = opts.maxLeaves
    this.nodes.set(0, { id: 0, parentId: -1, tick: 0, genes: [0, 0, 0, 0], children: [] })
  }

  addBirth(event: BirthEvent): void {
    const parent = this.nodes.get(event.parentId)
    if (parent) parent.children.push(event.childId)
    this.nodes.set(event.childId, {
      id: event.childId,
      parentId: event.parentId,
      tick: event.tick,
      genes: event.genes,
      children: [],
    })
    if (this.nodes.size > this.maxLeaves * 2) this.prune()
  }

  addBirthBatch(data: Uint32Array, count: number, tick: number): void {
    for (let i = 0; i < count; i++) {
      const base = i * 6
      this.addBirth({
        parentId: data[base],
        childId:  data[base + 1],
        tick,
        genes: [data[base + 2], data[base + 3], data[base + 4], data[base + 5]],
      })
    }
  }

  getParent(id: number): number | undefined {
    return this.nodes.get(id)?.parentId
  }

  leafCount(): number {
    let count = 0
    for (const node of this.nodes.values()) {
      if (node.children.length === 0) count++
    }
    return count
  }

  depth(id: number): number {
    let d = 0, cur = id
    while (this.nodes.get(cur)?.parentId !== -1 && this.nodes.get(cur) !== undefined) {
      cur = this.nodes.get(cur)!.parentId
      d++
      if (d > 10000) break
    }
    return d
  }

  private prune(): void {
    const leaves: number[] = []
    for (const [id, node] of this.nodes.entries()) {
      if (node.children.length === 0) leaves.push(id)
    }
    const half = Math.floor(this.maxLeaves / 2)
    const sorted = [...leaves].sort(
      (a, b) => (this.nodes.get(a)?.tick ?? 0) - (this.nodes.get(b)?.tick ?? 0)
    )
    const keepLeaves = new Set([
      ...sorted.slice(0, half),    // oldest half
      ...sorted.slice(-half),      // newest half
    ])
    const keep = new Set<number>()
    for (const id of keepLeaves) {
      let cur: number | undefined = id
      while (cur !== undefined && !keep.has(cur)) {
        keep.add(cur)
        cur = this.nodes.get(cur)?.parentId
        if (cur === -1) break
      }
    }
    for (const id of this.nodes.keys()) {
      if (!keep.has(id)) this.nodes.delete(id)
    }
    // Clean up stale children references from deleted nodes
    for (const node of this.nodes.values()) {
      node.children = node.children.filter(cid => this.nodes.has(cid))
    }
  }

  getTree(): Record<number, PhylogenyNode> {
    return Object.fromEntries(this.nodes)
  }
}
