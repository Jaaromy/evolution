import { useSimStore } from '../state/store'
import { HELP, LABELS } from './help-text'

export function ControlsPanel() {
  const mutationRate     = useSimStore(s => s.params.mutationRate)
  const stressorStrength = useSimStore(s => s.params.stressorStrength)
  const setParam         = useSimStore(s => s.setParam)

  return (
    <div style={{ padding: '8px 0', display: 'flex', flexDirection: 'column', gap: 8 }}>
      <label title={HELP.mutationRate} style={{ display: 'flex', flexDirection: 'column', gap: 2, fontSize: 12 }}>
        <span>{LABELS.mutationRate} {mutationRate.toFixed(3)}</span>
        <input type="range" min={0} max={1} step={0.001} value={mutationRate}
          onChange={e => setParam('mutationRate', parseFloat(e.target.value))} />
      </label>
      <label title={HELP.stressorStrength} style={{ display: 'flex', flexDirection: 'column', gap: 2, fontSize: 12 }}>
        <span>{LABELS.stressorStrength} {stressorStrength.toFixed(2)}</span>
        <input type="range" min={0} max={1} step={0.01} value={stressorStrength}
          onChange={e => setParam('stressorStrength', parseFloat(e.target.value))} />
      </label>
    </div>
  )
}
