// One colour per sort of work, not per name: on a timeline the question is
// "what is this GPU doing", and the label says which one it is.
//
// The three that share a GPU lane (compute, communication, copies) and the two
// that share a CPU lane (ops, waiting) were checked for colour-blind
// separation against both surfaces. Everything structural is grey.

import { K, isCommName, isWaitName } from './kinds.js'

export const CLASSES = ['compute', 'comm', 'copy', 'op', 'call', 'wait', 'module', 'python', 'range', 'other']
const C = Object.fromEntries(CLASSES.map((c, i) => [c, i]))

const FILL = {
  dark: ['#e76624', '#9887ef', '#00a888', '#338ced', '#5f6672', '#d28e05', '#3b3b44', '#2b2b31', '#33333a', '#4a4a52'],
  light: ['#f47230', '#6a4ce2', '#00b894', '#257de0', '#aab0bb', '#f2a600', '#d5d5dd', '#e7e7ec', '#dcdce3', '#c3c3cb'],
}
const INK = {
  dark: ['#17100c', '#100c24', '#00140f', '#04121f', '#f1f1f3', '#1a1200', '#e4e4e8', '#a5a5ad', '#e4e4e8', '#ededee'],
  light: ['#1b0d05', '#ffffff', '#00211a', '#ffffff', '#1b1b1e', '#221700', '#1b1b1e', '#55555d', '#1b1b1e', '#1b1b1e'],
}
const SURFACE = { dark: '#18181a', light: '#ffffff' }

const KIND_CLASS = [
  C.op, C.range, C.python, C.module, C.call, C.call, C.compute, C.copy, C.copy, C.range, C.wait, C.other, C.other, C.other, C.call,
]

const hex = (s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16))
function mix(a, b, t) {
  const x = hex(a), y = hex(b)
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(',')})`
}

export const LEVELS = 8
const SHADES = 3
// paint[theme][class * SHADES + shade][level]: level LEVELS is solid, below it
// fades to the surface, for pixels that were busy only part of the time.
export const paint = Object.fromEntries(['dark', 'light'].map((theme) => [theme, CLASSES.flatMap((_, c) =>
  Array.from({ length: SHADES }, (__, s) => {
    const base = mix(FILL[theme][c], SURFACE[theme], s * 0.13)
    const solid = base.match(/\d+/g).map(Number)
    const bg = hex(SURFACE[theme])
    return Array.from({ length: LEVELS + 1 }, (___, l) =>
      `rgb(${solid.map((v, i) => Math.round(bg[i] + (v - bg[i]) * (0.18 + 0.82 * l / LEVELS))).join(',')})`)
  }))]))
export const ink = INK
export const fill = FILL

/** Which paint each name gets, by kind: a lookup rather than a decision per event. */
const cache = new WeakMap()
export function paintOf(m) {
  let t = cache.get(m)
  if (!t) {
    const n = m.names.length
    const shade = Uint8Array.from(m.names, (s) => {
      let h = 7
      for (let i = 0; i < s.length; i++) { h = Math.imul(h, 31) + s.charCodeAt(i) | 0 }
      return (h >>> 4) % SHADES
    })
    const special = new Uint8Array(n)
    m.names.forEach((s, i) => { special[i] = isWaitName(s) ? 1 : isCommName(s) ? 2 : 0 })
    t = (i) => {
      const k = m.kind[i], id = m.name[i]
      let c = KIND_CLASS[k]
      if (special[id] === 1 && (k === K.runtime || k === K.driver)) { c = C.wait }
      if (special[id] === 2 && k === K.kernel) { c = C.comm }
      return c * SHADES + (c <= C.op ? shade[id] : 0)
    }
    cache.set(m, t)
  }
  return t
}
export const classOfPaint = (p) => (p / SHADES) | 0
