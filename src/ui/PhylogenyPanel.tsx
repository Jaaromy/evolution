import { useEffect, useRef, useState } from 'react'
import { useSimStore } from '../state/store'
import type { PhylogenyNode } from '../sim/phylogeny'
import { HELP } from './help-text'

type TraitKey = 'speed' | 'resistance' | 'metabolism' | 'reproduction'

const TRAIT_INDEX: Record<TraitKey, number> = {
  speed: 0, resistance: 1, metabolism: 2, reproduction: 3,
}

function geneToColor(gene: number): string {
  const hue = Math.round((1 - gene / 4294967295) * 120)  // 120=green (low), 0=red (high)
  return `hsl(${hue}, 75%, 55%)`
}

function drawDendrogram(
  canvas: HTMLCanvasElement,
  tree: Record<number, PhylogenyNode>,
  traitIdx: number,
): void {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)

  const nodes = Object.values(tree)
  if (nodes.length === 0) return

  const leaves = nodes.filter(n => n.children.length === 0)
  if (leaves.length === 0) return

  const maxTick = Math.max(...nodes.map(n => n.tick), 1)
  const W = canvas.width
  const H = canvas.height

  // Assign Y to leaves (evenly spaced)
  const nodeY = new Map<number, number>()
  leaves.forEach((leaf, i) => {
    nodeY.set(leaf.id, (i + 0.5) * (H / leaves.length))
  })

  // Propagate Y up to internal nodes (average of children)
  for (let pass = 0; pass < 200; pass++) {
    for (const node of nodes) {
      if (nodeY.has(node.id)) continue
      const childYs = node.children
        .map(cid => nodeY.get(cid))
        .filter((y): y is number => y !== undefined)
      if (childYs.length > 0) {
        nodeY.set(node.id, childYs.reduce((a, b) => a + b, 0) / childYs.length)
      }
    }
  }

  // Draw edges: horizontal segment + vertical fork connector
  for (const node of nodes) {
    const y = nodeY.get(node.id)
    if (y === undefined || node.parentId === -1) continue
    const parent = tree[node.parentId]
    if (!parent) continue
    const parentY = nodeY.get(node.parentId)
    if (parentY === undefined) continue

    const x       = 2 + (node.tick   / maxTick) * (W - 4)
    const parentX = 2 + (parent.tick / maxTick) * (W - 4)

    ctx.strokeStyle = geneToColor(node.genes[traitIdx])
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(parentX, parentY)
    ctx.lineTo(parentX, y)   // vertical connector at fork
    ctx.lineTo(x, y)         // horizontal to this node
    ctx.stroke()
  }
}

export function PhylogenyPanel() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const phylogeny = useSimStore(s => s.phylogeny)
  const [trait, setTrait] = useState<TraitKey>('resistance')

  useEffect(() => {
    if (!canvasRef.current || !phylogeny) return
    const canvas = canvasRef.current
    canvas.width  = canvas.offsetWidth || 300
    canvas.height = 200
    drawDendrogram(canvas, phylogeny, TRAIT_INDEX[trait])
  }, [phylogeny, trait])

  return (
    <div
      title={HELP.phylogeny}
      style={{ fontFamily: 'monospace', fontSize: 11, background: '#111', padding: 8, borderRadius: 4 }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
        <span style={{ color: '#888', fontSize: 10 }}>Phylogeny</span>
        <select
          value={trait}
          onChange={e => setTrait(e.target.value as TraitKey)}
          style={{
            background: '#222', color: '#aaa',
            border: '1px solid #444', borderRadius: 2,
            fontSize: 10, padding: '1px 4px',
          }}
        >
          <option value="speed">Speed</option>
          <option value="resistance">Resistance</option>
          <option value="metabolism">Metabolism</option>
          <option value="reproduction">Reproduction</option>
        </select>
      </div>
      {phylogeny
        ? <canvas ref={canvasRef} style={{ width: '100%', height: 200, display: 'block' }} />
        : <div style={{ color: '#555', fontSize: 10 }}>Waiting for first snapshot…</div>
      }
    </div>
  )
}
