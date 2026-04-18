import { WebGpuGate } from './ui/WebGpuGate'
import { TimeBar } from './ui/TimeBar'
import { ControlsPanel } from './ui/ControlsPanel'
import { EventLog } from './ui/EventLog'

export default function App() {
  return (
    <WebGpuGate>
      <div style={{ display: 'flex', height: '100vh', background: '#0a0a0a', color: '#e0e0e0' }}>
        <canvas id="petri-canvas" style={{ flex: 1 }} />
        <aside style={{ width: 320, display: 'flex', flexDirection: 'column', gap: 8, padding: 8 }}>
          <TimeBar />
          <ControlsPanel />
          <EventLog />
        </aside>
      </div>
    </WebGpuGate>
  )
}
