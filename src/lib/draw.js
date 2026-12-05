// Painting lanes onto a canvas. The cost is per pixel, not per event: anything
// narrower than a pixel is stepped over with a binary search, and its column is
// drawn as strongly as it was busy -- so an idle GPU looks idle at any zoom.

import { CLASSES, LEVELS, classOfPaint, ink, paint, paintOf } from './colors.js'
import { lowerBound, short } from './model.js'

/**
 * The colour a pixel column gets: that of the class with the most time in it,
 * or a sprinkle of tiny memsets would turn a computing GPU green. A column can
 * hold a million events, so past a few dozen it goes by a sample.
 */
const spent = new Float64Array(CLASSES.length), longest = new Float64Array(CLASSES.length), shade = new Uint8Array(CLASSES.length)
function dominant(colour, dur, at, i, j) {
  if (j - i === 1) { return colour(at(i)) }
  spent.fill(0)
  longest.fill(-1)
  const step = Math.max(1, (j - i) / 48)
  for (let n = i; n < j; n += step) {
    const e = at(Math.floor(n)), p = colour(e), q = classOfPaint(p)
    spent[q] += dur[e]
    if (dur[e] > longest[q]) { longest[q] = dur[e]; shade[q] = p }
  }
  let best = -1
  for (let q = 0; q < spent.length; q++) { if (longest[q] >= 0 && (best < 0 || spent[q] > spent[best])) { best = q } }
  return shade[best]
}

const FONT = '11px ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

/**
 * @param c 2d context, in CSS pixels
 * @param o {m, lo, hi, x0, y, h, a, b, k, theme, dim, only}: events [lo, hi) of one
 *   lane; window [a, b] in the trace's own time at k px/µs from x0; `only`, a
 *   sorted list of event ids, draws just those. `dim`, the ink to label faded
 *   events with: they are set back, not hidden, so their names stay readable.
 */
export function drawLane(c, o) {
  const { m, x0, y, h, a, b, k, theme, only, dim } = o
  const { ts, dur, cum } = m
  const colour = paintOf(m), table = paint[theme]
  // `at` walks either the lane or the filtered list; both are in time order.
  let i, hi
  const at = only ? (n) => only[n] : (n) => n
  const seek = (t, from) => {
    if (!only) { return lowerBound(ts, t, from, hi) }
    let l = from, r = hi
    while (l < r) { const mid = (l + r) >>> 1; if (ts[only[mid]] < t) { l = mid + 1 } else { r = mid } }
    return l
  }
  let lo = o.lo
  hi = o.hi
  if (only) { lo = lowerBound(only, o.lo, 0, only.length); hi = lowerBound(only, o.hi, lo, only.length) }
  i = seek(a, lo)
  if (i > lo) { i-- }

  // Runs of like-coloured pixel columns are drawn as one rectangle.
  let runX = 0, runW = 0, runFill = ''
  const flush = () => { if (runW) { c.fillStyle = runFill; c.fillRect(runX, y, runW, h); runW = 0 } }
  while (i < hi) {
    const e = at(i)
    const t = ts[e]
    if (t >= b) { break }
    const w = dur[e] * k
    const x = x0 + (t - a) * k
    if (w >= 1) {
      flush()
      const p = colour(e)
      const left = Math.max(x, x0), right = Math.min(x + w, x0 + (b - a) * k)
      if (right > left) {
        c.fillStyle = table[p][dim ? 1 : LEVELS]
        // A hairline of surface between neighbours, where there is room for one.
        const width = Math.max(1, right - left - (w > 4 ? 1 : 0))
        c.fillRect(left, y, width, h)
        if (width > 28 && h > 12) {
          c.font = FONT
          c.fillStyle = dim || ink[theme][classOfPaint(p)]
          const s = fit(short(m, e), width - 8)
          if (s) { c.fillText(s, left + 4, y + h / 2 + 4, width - 7) }
        }
      }
      i++
      continue
    }
    const col = Math.floor(x)
    const stop = a + (col + 1 - x0) / k
    let j = Math.max(i + 1, seek(stop, i))
    if (j - 1 > i && dur[at(j - 1)] * k >= 1) { j-- } // wide enough to be drawn on its own
    // Moments (allocations) take no time, but a column with one in it has one.
    const busy = only || dur[e] === 0 ? 1 : Math.min(1, (cum[at(j - 1) + 1] - cum[e]) * k)
    const f = table[dominant(colour, dur, at, i, j)][dim ? 0 : Math.round(busy * LEVELS)]
    if (f === runFill && col === runX + runW) { runW++ } else if (col >= x0) { flush(); runX = col; runW = 1; runFill = f }
    i = j
  }
  flush()
}

// Average width of a character at FONT: measuring every label costs more than
// drawing it.
const CHAR = 5.9
function fit(s, width) {
  const n = Math.floor(width / CHAR)
  if (s.length <= n) { return s }
  return n >= 4 ? `${s.slice(0, n - 1)}…` : ''
}

const peaks = new WeakMap()
export function maxOf(counter) {
  if (!peaks.has(counter)) { peaks.set(counter, counter.val.reduce((p, v) => Math.max(p, v), 0)) }
  return peaks.get(counter)
}

/** A step curve on a scale of 0 to `max`, up to time `end`, filled if `area` is given. */
export function drawCounter(c, { counter, max, end, x0, y, h, a, b, k, stroke, area }) {
  const { ts, val } = counter
  const n = ts.length
  b = Math.min(b, end)
  if (!max || b <= a || ts[0] >= b) { return }
  const x1 = x0 + (b - a) * k
  if (n === 1) { // one reading is a dot: nothing says it held before or after
    c.fillStyle = stroke
    c.beginPath()
    c.arc(x0 + (ts[0] - a) * k, y + h / 2, 3, 0, 7)
    c.fill()
    return
  }
  const Y = (v) => y + h - (v / max) * (h - 2)
  let i = Math.max(0, lowerBound(ts, a, 0, n) - 1)
  c.beginPath()
  let x = Math.max(x0, x0 + (ts[i] - a) * k)
  const left = x
  c.moveTo(x, Y(val[i]))
  while (i < n && ts[i] < b) {
    // The highest value in each pixel: a spike matters more than its neighbours.
    const stop = a + (Math.floor(x) + 1 - x0) / k
    const j = Math.max(i + 1, lowerBound(ts, stop, i, n))
    let top = 0
    for (let q = i; q < j; q++) { if (val[q] > top) { top = val[q] } }
    c.lineTo(x, Y(top))
    c.lineTo(x, Y(val[j - 1]))
    c.lineTo(Math.min(x1, x0 + ((j < n ? ts[j] : b) - a) * k), Y(val[j - 1]))
    i = j
    if (i < n) { x = Math.max(x, x0 + (ts[i] - a) * k) }
  }
  c.strokeStyle = stroke
  c.lineWidth = 1.5
  c.stroke()
  c.lineWidth = 1
  if (!area) { return }
  c.lineTo(x1, y + h)
  c.lineTo(left, y + h)
  c.closePath()
  c.fillStyle = area
  c.globalAlpha = 0.6
  c.fill()
  c.globalAlpha = 1
}

/** Ruler steps of 1, 2 or 5 about `px` apart. */
export function tickStep(k, px = 110) {
  const raw = px / k
  const mag = 10 ** Math.floor(Math.log10(raw))
  const r = raw / mag
  return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * mag
}

/** Size a canvas for the screen and return a context in CSS pixels. */
export function prepare(canvas, w, h) {
  const r = window.devicePixelRatio || 1
  const W = Math.round(w * r), H = Math.round(h * r)
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H }
  const c = canvas.getContext('2d')
  c.setTransform(r, 0, 0, r, 0, 0)
  c.clearRect(0, 0, w, h)
  return c
}
