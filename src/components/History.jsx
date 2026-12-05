import { useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { LEVELS, paint, paintOf } from '../lib/colors.js'
import { count, time } from '../lib/format.js'
import { KIND_LABEL } from '../lib/kinds.js'
import { matching, short, trackOf } from '../lib/model.js'
import { useStore } from '../store.js'

const ROW = 20
// Browsers stop laying out somewhere past ten million pixels, which is half a
// million rows. Longer lists scroll proportionally instead.
const TALLEST = 8e6

/**
 * Every event in the order it happened, beside the timeline. The
 * two share the store's selection, window, range and search, so each follows
 * the other without either knowing.
 */
export default function History({ m }) {
  const view = useStore((s) => s.view)
  const range = useStore((s) => s.range)
  const selected = useStore((s) => s.selected)
  const query = useDeferredValue(useStore((s) => s.query))
  const theme = useStore((s) => s.theme)
  const { reveal } = useStore.getState()
  const [kind, setKind] = useState(-1)
  const box = useRef(null)
  const [scroll, setScroll] = useState(0)
  const [h, setH] = useState(400)

  const kinds = useMemo(() => {
    const n = KIND_LABEL.map(() => 0)
    for (const k of m.kind) { n[k]++ }
    return n
  }, [m])
  const ids = useMemo(() => {
    const hit = matching(m, query)
    const all = m.byTime
    return kind < 0 && !hit ? all : all.filter((i) => (kind < 0 || m.kind[i] === kind) && (!hit || hit[m.name[i]]))
  }, [m, kind, query])

  const at = selected ?? -1
  // Where the list should be: at the selected event, or else where the timeline is.
  const focus = at >= 0 ? m.ts[at] : range ? range[0] : view ? view[0] : null
  const pos = useMemo(() => (focus === null ? -1 : find(m, ids, focus, at)), [m, ids, focus, at])

  const total = ids.length * ROW
  const tall = Math.min(total, TALLEST)
  const scale = total > tall ? (total - h) / (tall - h) : 1

  useLayoutEffect(() => {
    const ro = new ResizeObserver(([x]) => setH(x.contentRect.height))
    ro.observe(box.current)
    return () => ro.disconnect()
  }, [])
  useEffect(() => {
    const el = box.current
    const y = pos * ROW, top = el.scrollTop * scale
    if (pos >= 0 && (y < top || y + ROW > top + el.clientHeight)) { el.scrollTop = (y - el.clientHeight / 2) / scale }
  }, [pos, scale])

  const onKey = (e) => {
    const page = Math.floor(h / ROW) - 1
    const d = { ArrowDown: 1, ArrowUp: -1, PageDown: page, PageUp: -page, Home: -Infinity, End: Infinity }[e.key]
    if (!d || !ids.length) { return }
    e.preventDefault()
    e.stopPropagation() // the timeline has its own use for the arrows
    reveal(ids[Math.max(0, Math.min(ids.length - 1, pos + d))], 'see')
  }

  const top = scroll * scale
  const first = Math.floor(top / ROW)
  const rows = []
  for (let n = first; n < Math.min(ids.length, first + Math.ceil(h / ROW) + 1); n++) {
    const i = ids[n]
    const t = m.ts[i]
    const lit = range ? t >= range[0] && t < range[1] : view && t >= view[0] && t < view[1]
    rows.push(
      <div
        key={i} role="option" aria-selected={i === at} className={`hrow${i === at ? ' on' : ''}${lit ? ' lit' : ''}`}
        title={`${m.names[m.name[i]]}\n${m.threads[trackOf(m, i).thread].label}`}
        style={{ top: n * ROW - top }} onClick={() => reveal(i, 'see')}
      >
        <span className="t">{(m.ts[i] / 1000).toFixed(3)} ms</span>
        <i style={{ background: paint[theme][paintOf(m)(i)][LEVELS] }} />
        <span className="nm">{short(m, i)}</span>
        <span className="d">{m.dur[i] > 0 ? time(m.dur[i]) : ''}</span>
      </div>,
    )
  }

  return (
    <section className="hist" aria-label="History">
      <div className="hist-bar">
        <select value={kind} onChange={(e) => setKind(Number(e.target.value))} aria-label="Kind of event">
          <option value={-1}>Every event</option>
          {kinds.map((n, k) => n > 0 && <option key={k} value={k}>{KIND_LABEL[k]} ({count(n)})</option>)}
        </select>
        <span className="muted num">{count(ids.length)}</span>
      </div>
      <div ref={box} className="hist-list num" role="listbox" aria-label="Events in time order" tabIndex={0} onKeyDown={onKey} onScroll={(e) => setScroll(e.currentTarget.scrollTop)}>
        <div style={{ height: tall }}><div className="hist-rows" style={{ height: Math.min(h, total) }}>{rows}</div></div>
        {!ids.length && <p className="muted">No events match.</p>}
      </div>
    </section>
  )
}

/** Where event `at` is in `ids`; failing that, the first one from `t` on. */
function find(m, ids, t, at) {
  let lo = 0, hi = ids.length
  while (lo < hi) { const q = (lo + hi) >>> 1; if (m.ts[ids[q]] < t - 0.001) { lo = q + 1 } else { hi = q } }
  for (let n = lo; n < ids.length && m.ts[ids[n]] <= t + 0.001; n++) { if (ids[n] === at) { return n } }
  return Math.min(lo, ids.length - 1)
}
