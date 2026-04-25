import { useSimStore } from '../state/store'
import { HELP, LABELS } from './help-text'
import { SeedControls } from './SeedControls'

export function TimeBar() {
  const { paused, speed, tick, setPaused, setSpeed } = useSimStore()
  return (
    <div style={{ fontFamily: 'monospace', padding: '8px', background: '#111', borderRadius: 4, display: 'flex', flexDirection: 'column', gap: 6 }}>
      <div>{LABELS.tick} {tick.toLocaleString()}</div>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        <button title={HELP.playPause} onClick={() => setPaused(!paused)}>{paused ? LABELS.play : LABELS.pause}</button>
        <label title={HELP.speed}>
          {LABELS.speed}
          <input
            type="range" min={0.1} max={100} step={0.1} value={speed}
            onChange={e => setSpeed(Number(e.target.value))}
            style={{ marginLeft: 4 }}
          />
          {speed.toFixed(1)}×
        </label>
      </div>
      <SeedControls />
    </div>
  )
}
