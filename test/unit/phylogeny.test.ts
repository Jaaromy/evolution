import { describe, it, expect } from 'vitest'
import { PhylogenyTracker, PhylogenyNode } from '../../src/sim/phylogeny'

describe('PhylogenyTracker', () => {
  it('records birth event and can retrieve parent', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 10, genomeHash: 0xABC })
    expect(tracker.getParent(1)).toBe(0)
  })

  it('prunes to maxLeaves when exceeded', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 5 })
    for (let i = 1; i <= 10; i++) {
      tracker.addBirth({ parentId: 0, childId: i, tick: i, genomeHash: i })
    }
    expect(tracker.leafCount()).toBeLessThanOrEqual(5)
  })

  it('lineage depth is correct', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 1, genomeHash: 0 })
    tracker.addBirth({ parentId: 1, childId: 2, tick: 2, genomeHash: 0 })
    tracker.addBirth({ parentId: 2, childId: 3, tick: 3, genomeHash: 0 })
    expect(tracker.depth(3)).toBe(3)
  })
})
