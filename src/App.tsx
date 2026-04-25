import { WebGpuGate } from './ui/WebGpuGate'
import { PetriCanvas } from './ui/PetriCanvas'
import { TimeBar } from './ui/TimeBar'
import { ControlsPanel } from './ui/ControlsPanel'
import { EventLog } from './ui/EventLog'
import { HistogramPanel } from './ui/HistogramPanel'
import { DiversityPanel } from './ui/DiversityPanel'
import { PhylogenyPanel } from './ui/PhylogenyPanel'

export default function App() {
  return (
    <WebGpuGate>
      <div style={{ display: 'flex', flex: 1, minHeight: 0, overflow: 'hidden', background: '#111827', color: '#e0e0e0' }}>
        <PetriCanvas />
        <aside style={{ width: 320, minHeight: 0, display: 'flex', flexDirection: 'column', gap: 8, padding: 8, overflowY: 'auto', background: '#111827' }}>
          <TimeBar />
          <ControlsPanel />
          <HistogramPanel />
          <DiversityPanel />
          <PhylogenyPanel />
          <EventLog />
        </aside>
      </div>
    </WebGpuGate>
  )
}
