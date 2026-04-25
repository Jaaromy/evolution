import { useState } from 'react'
import { useSimStore } from '../state/store'
import { HELP, LABELS } from './help-text'
import { parseSeed, formatSeed } from './seed-utils'

const BTN: React.CSSProperties = {
  padding: '2px 6px',
  background: '#334',
  color: '#eee',
  border: '1px solid #556',
  borderRadius: 4,
  cursor: 'pointer',
  fontSize: 11,
}

export function SeedControls() {
  const seedInput   = useSimStore(s => s.params.seedInput)
  const savedSeeds  = useSimStore(s => s.savedSeeds)
  const restartSeed = useSimStore(s => s.restartSeed)
  const setParam    = useSimStore(s => s.setParam)
  const restart     = useSimStore(s => s.restart)
  const saveSeed    = useSimStore(s => s.saveSeed)
  const deleteSeed  = useSimStore(s => s.deleteSeed)

  const [saveName, setSaveName] = useState('')
  const [selectedSave, setSelectedSave] = useState('')

  const parsed = parseSeed(seedInput)
  const valid  = parsed !== null

  function handleNewSim() {
    if (!valid) return
    restart(parsed!)
  }

  function handleRandomize() {
    const r = (Math.random() * 0xFFFFFFFF) | 0
    setParam('seedInput', formatSeed(r >>> 0))
  }

  function handleSave() {
    if (!saveName.trim() || !valid) return
    const isDup = savedSeeds.some(s => s.name === saveName.trim())
    if (isDup && !window.confirm(`Overwrite saved seed "${saveName.trim()}"?`)) return
    saveSeed(saveName.trim(), parsed!)
    setSaveName('')
  }

  function handleLoadSelect(name: string) {
    setSelectedSave(name)
    const found = savedSeeds.find(s => s.name === name)
    if (found) setParam('seedInput', formatSeed(found.seed))
  }

  function handleDelete() {
    if (!selectedSave) return
    deleteSeed(selectedSave)
    setSelectedSave('')
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12 }}>
      <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
        <span title={HELP.seedInput}>{LABELS.seedInput}</span>
        <input
          title={HELP.seedInput}
          value={seedInput}
          onChange={e => setParam('seedInput', e.target.value)}
          style={{
            width: 90,
            background: valid ? '#1a1a2e' : '#3a1a1a',
            color: '#eee',
            border: `1px solid ${valid ? '#556' : '#a33'}`,
            borderRadius: 3,
            padding: '2px 4px',
            fontSize: 11,
          }}
        />
        <button title={HELP.randomizeSeed} onClick={handleRandomize} style={BTN}>
          {LABELS.randomizeSeed}
        </button>
        <button
          title={HELP.newSim}
          onClick={handleNewSim}
          disabled={!valid}
          style={{ ...BTN, opacity: valid ? 1 : 0.4 }}
        >
          {LABELS.newSim}
        </button>
        <span style={{ color: '#888', fontSize: 10 }}>#{restartSeed}</span>
      </div>

      <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
        <input
          placeholder="name"
          value={saveName}
          onChange={e => setSaveName(e.target.value)}
          style={{
            width: 70,
            background: '#1a1a2e',
            color: '#eee',
            border: '1px solid #556',
            borderRadius: 3,
            padding: '2px 4px',
            fontSize: 11,
          }}
        />
        <button
          title={HELP.saveSeed}
          onClick={handleSave}
          disabled={!valid || !saveName.trim()}
          style={{ ...BTN, opacity: (valid && saveName.trim()) ? 1 : 0.4 }}
        >
          {LABELS.saveSeed}
        </button>
      </div>

      {savedSeeds.length > 0 && (
        <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
          <select
            title={HELP.loadSeed}
            value={selectedSave}
            onChange={e => handleLoadSelect(e.target.value)}
            style={{
              background: '#1a1a2e',
              color: '#eee',
              border: '1px solid #556',
              borderRadius: 3,
              fontSize: 11,
              padding: '2px 4px',
              flexGrow: 1,
            }}
          >
            <option value="">— saved seeds —</option>
            {savedSeeds.map(s => (
              <option key={s.name} value={s.name}>{s.name} ({s.seed})</option>
            ))}
          </select>
          <button
            title={HELP.deleteSeed}
            onClick={handleDelete}
            disabled={!selectedSave}
            style={{ ...BTN, opacity: selectedSave ? 1 : 0.4 }}
          >
            {LABELS.deleteSeed}
          </button>
        </div>
      )}
    </div>
  )
}
