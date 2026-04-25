import { useSimStore } from '../state/store'
import { HELP, LABELS } from './help-text'

export function ControlsPanel() {
  const mutationRate     = useSimStore(s => s.params.mutationRate)
  const stressorStrength = useSimStore(s => s.params.stressorStrength)
  const pipetteActive    = useSimStore(s => s.params.pipetteActive)
  const pipetteRadius    = useSimStore(s => s.params.pipetteRadius)
  const pipetteAmount    = useSimStore(s => s.params.pipetteAmount)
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
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12 }}>
        <button
          title={HELP.pipetteToggle}
          onClick={() => setParam('pipetteActive', !pipetteActive)}
          style={{
            padding: '4px 8px',
            background: pipetteActive ? '#2a6' : '#334',
            color: '#eee',
            border: '1px solid #556',
            borderRadius: 4,
            cursor: 'pointer',
            fontWeight: pipetteActive ? 'bold' : 'normal',
          }}
        >
          {LABELS.pipetteToggle} {pipetteActive ? 'ON' : 'OFF'}
        </button>
        <label title={HELP.pipetteRadius} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          <span>{LABELS.pipetteRadius} {pipetteRadius}</span>
          <input type="range" min={5} max={150} step={1} value={pipetteRadius}
            onChange={e => setParam('pipetteRadius', parseInt(e.target.value))} />
        </label>
        <label title={HELP.pipetteAmount} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          <span>{LABELS.pipetteAmount} {pipetteAmount.toFixed(2)}</span>
          <input type="range" min={0} max={1} step={0.01} value={pipetteAmount}
            onChange={e => setParam('pipetteAmount', parseFloat(e.target.value))} />
        </label>
      </div>
    </div>
  )
}
