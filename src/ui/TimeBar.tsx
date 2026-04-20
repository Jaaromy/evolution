import { useSimStore } from '../state/store'
import { HELP, LABELS } from './help-text'

export function TimeBar() {
  const { paused, speed, tick, setPaused, setSpeed, restart } = useSimStore()
  return (
    <div style={{ fontFamily: 'monospace', padding: '8px', background: '#111', borderRadius: 4 }}>
      <div>{LABELS.tick} {tick.toLocaleString()}</div>
      <div style={{ display: 'flex', gap: 8, marginTop: 4 }}>
        <button title={HELP.newSim} onClick={() => restart(Math.random() * 0xFFFFFFFF | 0)}>{LABELS.newSim}</button>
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
    </div>
  )
}
