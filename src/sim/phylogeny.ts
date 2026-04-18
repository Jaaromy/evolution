interface BirthEvent {
  parentId: number
  childId: number
  tick: number
  genomeHash: number
}

export interface PhylogenyNode {
  id: number
  parentId: number
  tick: number
  genomeHash: number
  children: number[]
}

export class PhylogenyTracker {
  private nodes = new Map<number, PhylogenyNode>()
  private maxLeaves: number

  constructor(opts: { maxLeaves: number }) {
    this.maxLeaves = opts.maxLeaves
    this.nodes.set(0, { id: 0, parentId: -1, tick: 0, genomeHash: 0, children: [] })
  }

  addBirth(event: BirthEvent): void {
    const parent = this.nodes.get(event.parentId)
    if (parent) parent.children.push(event.childId)
    this.nodes.set(event.childId, {
      id: event.childId,
      parentId: event.parentId,
      tick: event.tick,
      genomeHash: event.genomeHash,
      children: [],
    })
    if (this.nodes.size > this.maxLeaves * 2) this.prune()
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
      if (d > 10000) break  // cycle guard
    }
    return d
  }

  private prune(): void {
    const leaves: number[] = []
    for (const [id, node] of this.nodes.entries()) {
      if (node.children.length === 0) leaves.push(id)
    }
    const keep = new Set<number>()
    const sorted = leaves
      .sort((a, b) => (this.nodes.get(b)?.tick ?? 0) - (this.nodes.get(a)?.tick ?? 0))
      .slice(0, this.maxLeaves)
    for (const id of sorted) {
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
  }

  getTree(): Map<number, PhylogenyNode> {
    return this.nodes
  }
}
