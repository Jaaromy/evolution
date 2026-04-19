import { useSimStore } from '../state/store'
import { HELP } from './help-text'
export function DiversityPanel() {
  const stats = useSimStore(s => s.stats)
  return (
    <div style={{ fontFamily: 'monospace', fontSize: 11, background: '#111', padding: 8, borderRadius: 4 }}>
      <div title={HELP.shannonDiversity}>Shannon diversity: {stats ? stats.diversityIndex.toFixed(3) : '—'}</div>
      <div title={HELP.dominantGenome}>Dominant genome: {stats ? `0x${stats.dominantGenomeHash.toString(16).padStart(8,'0')}` : '—'}</div>
      <div title={HELP.population}>Population: {stats ? stats.populationCount.toLocaleString() : '—'}</div>
    </div>
  )
}
