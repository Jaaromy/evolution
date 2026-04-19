import { HELP } from './help-text'
export function PhylogenyPanel() {
  return (
    <div title={HELP.phylogeny} style={{ fontFamily: 'monospace', fontSize: 11, background: '#111', padding: 8, borderRadius: 4, minHeight: 60 }}>
      <div style={{ color: '#555' }}>Phylogeny panel — wired up after GPU integration</div>
    </div>
  )
}
