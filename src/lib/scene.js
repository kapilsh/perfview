// Painting the timeline: the strip and ruler at the top, and the rows under it.
// Both take one `scene`, everything there is to know about what is on screen:
//   {m, a, b, k}          the trace, the window, and pixels per microsecond
//   {w, h, plot}          canvas size, and the width right of the labels
//   {rows, hits}          the layout, and what the search found
//   {view, span, selected, theme}
//   {started}             the GPU work the selected event started, as sorted ids, or null

import { fill, paint } from './colors.js'
import { drawCounter, drawLane, maxOf, prepare, tickStep } from './draw.js'
import { tick, time } from './format.js'
import { placeOf } from './layout.js'
import { G } from './kinds.js'
import { busyIn, devices, launchOf, partnerOf, steps, trackOf } from './model.js'

export const GUTTER = 178
const RULER = 24, BAND = 16
const FONT = '11px ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

export const HEAD_H = BAND + 6 + RULER

function colours() {
  const css = getComputedStyle(document.documentElement)
  const v = (n) => css.getPropertyValue(n).trim()
  return { text: v('--text'), dim: v('--text-dim'), faint: v('--text-faint'), border: v('--border'), strong: v('--border-strong'), surface: v('--bg-elevated'), tint: v('--tint'), brand: v('--brand') }
}

/** How busy the GPUs were over the whole trace, the window, and a ruler. */
export function paintHead(canvas, s) {
  const { m, a, b, k, w, plot, view, theme } = s
  const ui = colours()
  const c = prepare(canvas, w, HEAD_H)
  c.font = FONT
  const z = plot / m.span
  c.fillStyle = ui.surface
  c.fillRect(GUTTER, 2, plot, 14)
  const ds = devices(m)
  c.fillStyle = fill[theme][0]
  for (let x = 0; x < plot && ds.length; x++) {
    const u = ds.reduce((q, d) => q + busyIn(d, x / z, (x + 1) / z), 0) * z / ds.length
    if (u > 0.01) { c.fillRect(GUTTER + x, 16 - u * 14, 1, u * 14) }
  }
  const w0 = GUTTER + a * z, w1 = GUTTER + b * z
  c.fillStyle = ui.surface
  c.globalAlpha = 0.7
  c.fillRect(GUTTER, 2, w0 - GUTTER, BAND)
  c.fillRect(w1, 2, GUTTER + plot - w1, BAND)
  c.globalAlpha = 1
  c.strokeStyle = view ? ui.brand : ui.strong
  c.strokeRect(w0 + 0.5, 1.5, Math.max(2, w1 - w0 - 1), BAND)
  c.fillStyle = ui.faint
  c.fillText('GPU busy', 10, 13)

  const step = tickStep(k), y = HEAD_H - RULER
  for (let t = Math.ceil(a / step) * step; t < b; t += step) {
    const x = Math.round(GUTTER + (t - a) * k)
    c.fillStyle = ui.strong
    c.fillRect(x, y + 14, 1, 10)
    c.fillStyle = ui.dim
    if (x < w - 60) { c.fillText(tick(t, step), x + 5, y + 17) }
  }
  c.fillStyle = ui.faint
  c.fillText(`${time(b - a)} shown`, 10, y + 17)
}

export function paintRows(canvas, s, top) {
  const { m, a, b, k, w, h, plot, rows, hits, span, selected, started, theme } = s
  const ui = colours()
  const X = (t) => GUTTER + (t - a) * k
  const c = prepare(canvas, w, h)
  c.font = FONT
  const step = tickStep(k)
  c.fillStyle = ui.border
  for (let t = Math.ceil(a / step) * step; t < b; t += step) { c.fillRect(Math.round(X(t)), 0, 1, h) }

  for (const { rule } of rows) {
    if (!rule) { continue }
    c.fillStyle = rule.section ? ui.faint : ui.strong
    c.fillRect(0, rule.y - top, w, rule.section ? 2 : 1)
  }

  c.save()
  c.beginPath()
  c.rect(GUTTER, 0, plot, h)
  c.clip()
  for (const r of rows) {
    const y = r.y - top
    if (y > h || y + r.h < 0) { continue }
    const win = { x0: GUTTER, a, b, k }
    if (r.type === 'steps') {
      c.fillStyle = ui.surface
      c.fillRect(GUTTER, y, plot, r.h)
      paintSteps(c, m, y, r.h, X, w, ui)
    } else if (r.type === 'counter') {
      const job = { ...win, y, h: r.h, end: m.span, max: Math.max(maxOf(r.counter), r.ceiling ? maxOf(r.ceiling) : 0) }
      drawCounter(c, { ...job, counter: r.counter, stroke: fill[theme][3], area: paint[theme][9][2] })
      if (r.ceiling) { drawCounter(c, { ...job, counter: r.ceiling, stroke: ui.faint }) }
    } else {
      for (const t of r.tracks) {
        const only = started && t.track.group === G.gpu ? started : hits
        for (let n = 0; n < t.lanes; n++) {
          const ly = t.y + n * t.laneH - top
          if (ly > h || ly + t.laneH < 0) { continue }
          const lane = t.first + n
          const job = { ...win, m, lo: m.laneStart[lane], hi: m.laneStart[lane + 1], y: ly, h: t.laneH - 1, theme }
          drawLane(c, only ? { ...job, dim: ui.dim } : job)
          if (only?.length) { drawLane(c, { ...job, only }) }
        }
      }
    }
  }
  if (selected !== null) { paintSelected(c, s, top, X, ui) }
  if (span) {
    c.fillStyle = ui.tint
    c.fillRect(X(span[0]), 0, (span[1] - span[0]) * k, h)
    c.fillStyle = ui.brand
    c.fillRect(X(span[0]), 0, 1, h)
    c.fillRect(X(span[1]), 0, 1, h)
  }
  c.restore()
}

function paintSteps(c, m, y, h, X, w, ui) {
  for (const [n, s] of steps(m).entries()) {
    const x0 = Math.max(GUTTER, X(s.start)), x1 = Math.min(w, X(s.end))
    if (x1 <= x0) { continue }
    c.fillStyle = n % 2 ? ui.border : ui.strong
    c.fillRect(x0, y + 3, Math.max(1, x1 - x0 - 1), h - 6)
    c.fillStyle = ui.text
    if (x1 - x0 > 150) { c.fillText(`step ${s.step} · ${time(s.end - s.start)}`, x0 + 7, y + 16) } else if (x1 - x0 > 50) { c.fillText(`step ${s.step}`, x0 + 6, y + 16) }
  }
}

/**
 * The selected event, outlined, with lines to what launched it, what it
 * launched (the first and last, if many: they are all lit), and (dashed) its
 * forward or backward half. Nothing else has lines.
 */
function paintSelected(c, { m, rows, k, selected: i, started }, top, X, ui) {
  const box = (e) => {
    const p = placeOf(rows, m, e)
    return p && { x: X(m.ts[e]), w: Math.max(2, m.dur[e] * k), y: p.y - top, h: p.h - 1 }
  }
  const at = box(i)
  if (!at) { return }
  const work = m.threads[trackOf(m, i).thread].gpu ? [launchOf(m, i)] : started ?? []
  const ends = work.length > 3 ? [work[0], work.at(-1)] : work
  c.strokeStyle = ui.text
  for (const [list, dash] of [[ends, []], [[partnerOf(m, i)], [4, 3]]]) {
    c.setLineDash(dash)
    c.globalAlpha = 0.8
    for (const e of list) {
      const to = e >= 0 ? box(e) : null
      if (!to) { continue }
      const [p, q] = at.y < to.y ? [at, to] : [to, at]
      c.beginPath()
      c.moveTo(p.x + 1, p.y + p.h)
      c.bezierCurveTo(p.x + 1, (p.y + q.y) / 2, q.x + 1, (p.y + q.y) / 2, q.x + 1, q.y)
      c.stroke()
    }
  }
  c.setLineDash([])
  c.globalAlpha = 1
  c.lineWidth = 2
  c.strokeRect(at.x - 1, at.y - 1, at.w + 1, at.h + 2)
  c.lineWidth = 1
}
