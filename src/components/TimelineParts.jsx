// The DOM around the timeline's canvas.

import { LEVELS, classOfPaint, paint, paintOf } from '../lib/colors.js'
import { maxOf } from '../lib/draw.js'
import { bytes, count, time } from '../lib/format.js'
import { KIND_LABEL } from '../lib/kinds.js'
import { layersIn } from '../lib/layout.js'
import { short } from '../lib/model.js'
import { GUTTER } from '../lib/scene.js'
import { useStore } from '../store.js'

export function Toolbar({ m, found, onFind }) {
  const layers = useStore((s) => s.layers)
  const query = useStore((s) => s.query)
  const view = useStore((s) => s.view)
  const { toggleLayer, setQuery, setView } = useStore.getState()
  return (
    <div className="tl-bar">
      <div className="seg" role="group" aria-label="Layers">
        {layersIn(m).map(([key, label, title]) => (
          <button key={key} className={layers[key] ? 'on' : ''} aria-pressed={layers[key]} title={title} onClick={() => toggleLayer(key)}>{label}</button>
        ))}
      </div>
      <div className={`find${query ? ' on' : ''}`}>
        <input
          id="find" type="search" placeholder="Find an event  ( / )" value={query} aria-label="Find an event"
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') { onFind(e.shiftKey ? -1 : 1) }
            if (e.key === 'Escape') { setQuery(''); e.target.blur() }
          }}
        />
        {found !== null && <span className="hits num">{count(found)}</span>}
      </div>
      <button className="btn mini" disabled={!view} onClick={() => setView(0, Infinity)} title="Show everything (0)">Zoom out</button>
    </div>
  )
}

function peakOf({ counter, ceiling }) {
  const value = (x) => (counter.unit === 'bytes' ? bytes(x) : count(+x.toFixed(1)))
  if (counter.ts.length === 1) { return `${value(counter.val[0])}, one reading` }
  return `peak ${value(maxOf(counter))}${ceiling ? ` of ${value(maxOf(ceiling))}` : ''}`
}

export function Labels({ rows, onFold }) {
  return rows.map((r) => {
    if (r.type === 'steps') {
      return <div key={r.key} className="lb trace" style={{ top: r.y, height: r.h, width: GUTTER }}>Steps</div>
    }
    if (r.type === 'counter') {
      return <div key={r.key} className="lb faint" style={{ top: r.y, height: r.h, width: GUTTER }} title={r.label}>{r.label}<br />{peakOf(r)}</div>
    }
    return (
      <div key={r.key} className={`lb thread${r.folded ? ' folded' : ''}`} style={{ top: r.y, height: r.h, width: GUTTER }}>
        <button onClick={() => onFold(r.key, !r.folded)} aria-expanded={!r.folded} title={r.label}>{r.label}</button>
        {!r.folded && r.tracks.map((t) => t.label && (
          <span key={t.label} style={{ top: t.y - r.y }}>{t.label}</span>
        ))}
      </div>
    )
  })
}

export function Tip({ m, i, x, y, theme }) {
  const left = x > window.innerWidth - 380
  return (
    <div className="tip" style={{ top: Math.min(y + 14, window.innerHeight - 70), ...(left ? { right: window.innerWidth - x + 10 } : { left: x + 12 }) }}>
      <div className="nm"><i style={{ background: paint[theme][paintOf(m)(i)][LEVELS] }} />{short(m, i)}</div>
      <div className="num">{m.dur[i] > 0 && `${time(m.dur[i])} · `}{KIND_LABEL[m.kind[i]]}{classOfPaint(paintOf(m)(i)) === 5 ? ' · waiting' : ''}</div>
    </div>
  )
}

