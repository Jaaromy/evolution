import { describe, it, expect } from 'vitest'
import { PhylogenyTracker } from '../../src/sim/phylogeny'

describe('PhylogenyTracker', () => {
  it('records birth event and can retrieve parent', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 10, genes: [1, 2, 3, 4] })
    expect(tracker.getParent(1)).toBe(0)
  })

  it('prunes to maxLeaves when exceeded', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 4 })
    // 20 births triggers prune multiple times, converging to maxLeaves leaves
    for (let i = 1; i <= 20; i++) {
      tracker.addBirth({ parentId: 0, childId: i, tick: i, genes: [0, 0, 0, 0] })
    }
    expect(tracker.leafCount()).toBeLessThanOrEqual(4)
  })

  it('mixed prune retains both oldest and newest leaves', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 4 })
    // 20 births: after multiple prunes, tree stabilises with oldest [1,2] and newest [19,20]
    for (let i = 1; i <= 20; i++) {
      tracker.addBirth({ parentId: 0, childId: i, tick: i, genes: [0, 0, 0, 0] })
    }
    const tree = tracker.getTree()
    // Oldest 2 leaves (tick 1 and 2) retained by mixed prune
    expect(tree[1]).toBeDefined()
    expect(tree[2]).toBeDefined()
    // Newest 2 leaves (tick 19 and 20) retained by mixed prune
    expect(tree[19]).toBeDefined()
    expect(tree[20]).toBeDefined()
  })

  it('lineage depth is correct', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 1, genes: [0, 0, 0, 0] })
    tracker.addBirth({ parentId: 1, childId: 2, tick: 2, genes: [0, 0, 0, 0] })
    tracker.addBirth({ parentId: 2, childId: 3, tick: 3, genes: [0, 0, 0, 0] })
    expect(tracker.depth(3)).toBe(3)
  })

  it('addBirthBatch adds multiple births from flat Uint32Array', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    // Two events: (parentId=0, childId=1, genes=[10,20,30,40]) and (parentId=1, childId=2, genes=[50,60,70,80])
    const data = new Uint32Array([
      0, 1, 10, 20, 30, 40,
      1, 2, 50, 60, 70, 80,
    ])
    tracker.addBirthBatch(data, 2, 5)
    expect(tracker.getParent(1)).toBe(0)
    expect(tracker.getParent(2)).toBe(1)
    const tree = tracker.getTree()
    expect(tree[1].genes).toEqual([10, 20, 30, 40])
    expect(tree[2].genes).toEqual([50, 60, 70, 80])
    expect(tree[1].tick).toBe(5)
  })

  it('getTree returns a plain object (serializable)', () => {
    const tracker = new PhylogenyTracker({ maxLeaves: 100 })
    tracker.addBirth({ parentId: 0, childId: 1, tick: 1, genes: [1, 2, 3, 4] })
    const tree = tracker.getTree()
    expect(tree.constructor).toBe(Object)
    expect(JSON.parse(JSON.stringify(tree))).toBeTruthy()
  })
})
