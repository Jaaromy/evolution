import { useSimStore } from '../state/store'

export function EventLog() {
  const events = useSimStore(s => s.events)
  return (
    <div style={{ fontFamily: 'monospace', fontSize: 11, background: '#111',
                  padding: 8, height: 120, overflow: 'auto', borderRadius: 4 }}>
      {events.map((e, i) => (
        <div key={i} style={{ color: e.type === 'capacity_full' ? '#ff6b6b' : '#aaa' }}>
          [{e.tick}] {e.type}: {e.detail}
        </div>
      ))}
    </div>
  )
}
