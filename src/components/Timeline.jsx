import { useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { fill } from '../lib/colors.js'
import { layout, placeOf } from '../lib/layout.js'
import { eventAt, laneOf, launchOf, lowerBound, parents, search, trackOf, workOf } from '../lib/model.js'
import { GUTTER, HEAD_H, paintHead, paintRows } from '../lib/scene.js'
import { useStore } from '../store.js'
import { Labels, Tip, Toolbar } from './TimelineParts.jsx'

const LEGEND = [['compute', 0], ['communication', 1], ['copy / memset', 2], ['CPU op', 3], ['CUDA call', 4], ['waiting for GPU', 5]]

export default function Timeline({ m }) {
  const layers = useStore((s) => s.layers)
  const folds = useStore((s) => s.folds)
  const theme = useStore((s) => s.theme)
  const view = useStore((s) => s.view)
  const range = useStore((s) => s.range)
  const selected = useStore((s) => s.selected)
  const query = useDeferredValue(useStore((s) => s.query))
  const { setView, setRange, select, clear, fold, reveal } = useStore.getState()

  const { rows, height } = useMemo(() => layout(m, layers, folds), [m, layers, folds])
  const hits = useMemo(() => (query.trim() ? search(m, query) : null), [m, query])

  const started = useMemo(() => {
    const work = selected === null ? [] : workOf(m, selected)
    return work.length ? Uint32Array.from(work).sort() : null
  }, [m, selected])

  const scroller = useRef(null), canvas = useRef(null), head = useRef(null)
  const repaint = useRef(() => {})
  const pointer = useRef(null) // x over the plot, where keyboard zoom is centred
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [drag, setDrag] = useState(null) // a range being drawn: [from, to]
  const [hover, setHover] = useState(null)

  const [a, b] = view ?? [0, m.span]
  const plot = Math.max(1, size.w - GUTTER)
  const k = plot / (b - a)

  useLayoutEffect(() => {
    const el = scroller.current
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // ---- painting -------------------------------------------------------------

  useLayoutEffect(() => {
    if (!size.w) { return undefined }
    const scene = { m, a, b, k, w: size.w, h: size.h, plot, rows, hits, view, span: drag ?? range, selected, started, theme }
    paintHead(head.current, scene)
    repaint.current = () => paintRows(canvas.current, scene, scroller.current.scrollTop)
    repaint.current()
    return undefined
  }, [a, b, k, plot, size, rows, theme, m, selected, started, range, drag, hits, view])

  // ---- what is under the pointer ----------------------------------------------

  const hit = useCallback((x, y) => {
    for (const r of rows) {
      if (y < r.y || y >= r.y + r.h || r.type !== 'thread') { continue }
      const t = a + (x - GUTTER) / k
      for (const p of r.tracks) {
        if (y < p.y || y >= p.y + p.lanes * p.laneH) { continue }
        const lane = p.first + Math.floor((y - p.y) / p.laneH)
        let i = eventAt(m, lane, t)
        if (i < 0) { // forgive two pixels either side: many events are narrower
          const near = lowerBound(m.ts, t, m.laneStart[lane], m.laneStart[lane + 1])
          if (near < m.laneStart[lane + 1] && (m.ts[near] - t) * k < 2) { i = near }
          else if (near > m.laneStart[lane] && (t - m.ts[near - 1] - m.dur[near - 1]) * k < 2) { i = near - 1 }
        }
        return i < 0 ? null : { i, m }
      }
    }
    return null
  }, [rows, a, k, m])

  const at = (e) => {
    const r = canvas.current.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top + scroller.current.scrollTop }
  }

  const zoom = useCallback((f, x) => {
    const c = a + ((x ?? GUTTER + plot / 2) - GUTTER) / k
    setView(c - (c - a) * f, c + (b - c) * f)
  }, [a, b, k, plot, setView])

  // React's wheel listeners are passive, and this one has to stop the page zooming.
  useEffect(() => {
    const el = scroller.current
    const onWheel = (e) => {
      const px = e.deltaMode === 1 ? 24 : 1
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault()
        zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY * px)) * 0.006), Math.max(GUTTER, e.clientX - el.getBoundingClientRect().left))
      } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault()
        const d = (e.deltaX || e.deltaY) * px / k
        setView(a + d, b + d)
      }
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [zoom, setView, a, b, k])

  const onDown = (e) => {
    if (e.button === 2) { return }
    const p = at(e)
    if (p.x < GUTTER) { return }
    e.currentTarget.setPointerCapture(e.pointerId)
    const pan = e.shiftKey || e.button === 1
    const from = a + (p.x - GUTTER) / k
    let span = null, moved = false
    setHover(null)
    const move = (ev) => {
      const x = at(ev).x
      if (!moved && Math.abs(x - p.x) < 4) { return }
      moved = true
      const t = a + (Math.max(GUTTER, Math.min(size.w, x)) - GUTTER) / k
      if (pan) { const d = (p.x - x) / k; setView(a + d, b + d) } else { span = [Math.min(from, t), Math.max(from, t)]; setDrag(span) }
    }
    const el = e.currentTarget
    const up = () => {
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      setDrag(null)
      if (span) { setRange(span) } else if (!moved) {
        const h = hit(p.x, p.y)
        if (h) { select(h.i) } else { clear() }
      }
    }
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
  }

  const onMove = (e) => {
    const p = at(e)
    pointer.current = p.x > GUTTER ? p.x : null
    if (e.buttons) { return }
    const h = p.x > GUTTER ? hit(p.x, p.y) : null
    setHover(h ? { ...h, x: e.clientX, y: e.clientY } : null)
  }

  // The strip at the top: click or drag to go there.
  const onStrip = (e) => {
    const r = head.current.getBoundingClientRect()
    if (e.clientX - r.left < GUTTER || (e.type === 'pointermove' && !e.buttons)) { return }
    if (e.type === 'pointerdown') { e.currentTarget.setPointerCapture(e.pointerId) }
    const t = (e.clientX - r.left - GUTTER) / plot * m.span
    if (view) { setView(t - (b - a) / 2, t + (b - a) / 2) }
  }

  const find = useCallback((dir) => {
    if (!hits) { return }
    const cur = selected !== null ? m.ts[selected] : dir > 0 ? -Infinity : Infinity
    let best = -1
    for (const i of hits) {
      if ((m.ts[i] - cur) * dir > 0 && (best < 0 || (m.ts[best] - m.ts[i]) * dir > 0)) { best = i }
    }
    if (best >= 0) { reveal(best, 'see') }
  }, [hits, selected, m, reveal])

  useEffect(() => {
    const onKey = (e) => {
      if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) { return }
      const w = b - a
      const go = (i) => { if (i >= 0) { reveal(i, 'keep') } }
      const keys = {
        w: () => zoom(0.75, pointer.current), s: () => zoom(1 / 0.75, pointer.current),
        a: () => setView(a - w * 0.15, b - w * 0.15), d: () => setView(a + w * 0.15, b + w * 0.15),
        f: () => { if (range) { setView(...range) } else if (selected !== null) { reveal(selected) } },
        0: () => setView(0, m.span),
        Escape: clear,
        '/': () => document.getElementById('find')?.focus(),
      }
      if (selected !== null) {
        const l = laneOf(m, selected)
        keys.ArrowRight = () => go(selected + 1 < m.laneStart[l + 1] ? selected + 1 : -1)
        keys.ArrowLeft = () => go(selected - 1 >= m.laneStart[l] ? selected - 1 : -1)
        keys.ArrowUp = () => go(parents(m, selected).at(-1) ?? -1)
        keys.ArrowDown = () => {
          const t = trackOf(m, selected)
          if (l + 1 >= t.lane + t.lanes) { return }
          const j = lowerBound(m.ts, m.ts[selected], m.laneStart[l + 1], m.laneStart[l + 2])
          go(j < m.laneStart[l + 2] && m.ts[j] < m.ts[selected] + m.dur[selected] ? j : -1)
        }
      }
      const fn = keys[e.key]
      if (fn) { e.preventDefault(); fn() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [a, b, m, range, selected, zoom, setView, clear, reveal])

  // Bring the selected event's row on screen, with that of its other half (the
  // work it started, or the call that started it) if there is room for both.
  useEffect(() => {
    const p = selected === null ? null : placeOf(rows, m, selected)
    if (!p) { return }
    const other = started ? started[0] : launchOf(m, selected)
    const q = (other >= 0 && placeOf(rows, m, other)) || p
    const el = scroller.current, room = el.clientHeight
    let top = Math.min(p.y, q.y), end = Math.max(p.y + p.h, q.y + q.h)
    if (end - top > room) { top = p.y; end = p.y + p.h }
    if (top < el.scrollTop || end > el.scrollTop + room) { el.scrollTop = (top + end - room) / 2 }
  }, [selected, started, rows, m])

  return (
    <div className="tl">
      <Toolbar m={m} found={hits && hits.length} onFind={find} />
      <canvas
        ref={head} className="tl-head" style={{ height: HEAD_H, width: size.w }}
        onPointerDown={onStrip} onPointerMove={onStrip}
      />
      <div ref={scroller} className="tl-scroll" onScroll={() => repaint.current()}>
        <div style={{ height: Math.max(height, size.h), position: 'relative' }}>
          <canvas
            ref={canvas} className="tl-canvas" style={{ height: size.h }}
            onPointerDown={onDown} onPointerMove={onMove} onPointerLeave={() => setHover(null)}
            onDoubleClick={(e) => { const p = at(e); const h = hit(p.x, p.y); if (h) { reveal(h.i) } }}
          />
          <Labels rows={rows} onFold={fold} />
        </div>
      </div>
      <div className="tl-foot">
        <div className="legend">
          {LEGEND.map(([label, c]) => <span key={label}><i style={{ background: fill[theme][c] }} />{label}</span>)}
        </div>
        <span className="keys">Ctrl-scroll or <kbd>W</kbd><kbd>S</kbd> to zoom, <kbd>A</kbd><kbd>D</kbd> or shift-drag to pan, drag to select time</span>
      </div>
      {hover && <Tip {...hover} theme={theme} />}
    </div>
  )
}
