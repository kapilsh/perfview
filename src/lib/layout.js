// Which rows the timeline has.

import { G } from './kinds.js'
import { laneOf, steps, trackOf } from './model.js'

export const LANE = 18
const HEAD = 24, GAP = 7, FOLDED = 13, COUNTER = 34, SECTION = 10

export const LAYER_OF = {
  [G.gpuAnnotation]: 'ranges', [G.gpu]: 'gpu', [G.sync]: 'extra',
  [G.annotation]: 'ranges', [G.module]: 'modules', [G.python]: 'python', [G.op]: 'ops', [G.overhead]: 'extra', [G.memory]: 'allocs',
}
const GROUP_LABEL = { [G.annotation]: 'ranges', [G.module]: 'modules', [G.python]: 'python', [G.op]: 'ops', [G.gpuAnnotation]: 'ranges', [G.gpu]: '', [G.sync]: 'sync', [G.overhead]: '', [G.memory]: 'memory' }

export const LAYERS = [
  ['ranges', 'Ranges', 'record_function ranges, on the CPU and the GPU'],
  ['modules', 'Modules', 'nn.Module calls (recorded with with_stack=True)'],
  ['ops', 'Ops', 'ATen and autograd ops, and the CUDA calls they make'],
  ['python', 'Python', 'The Python call stack (recorded with with_stack=True)'],
  ['counters', 'Counters', 'GPU memory, power and clocks, where recorded'],
  ['allocs', 'Allocations', 'Each allocation and free, by the thread that made it (recorded with profile_memory=True)'],
  ['extra', 'Sync & overhead', 'CUDA synchronisation events and the profiler’s own overhead'],
]

/** The layers a trace has anything in. */
export function layersIn(m) {
  const has = new Set([...m.tracks.map((t) => LAYER_OF[t.group]), ...(m.counters.length ? ['counters'] : [])])
  return LAYERS.filter(([key]) => has.has(key))
}

/** The row of `rows` event i is drawn in: {y, h}, or null if it is hidden. */
export function placeOf(rows, m, i) {
  const t = trackOf(m, i)
  for (const r of rows) {
    const p = r.tracks?.find((x) => x.track === t)
    if (!p) { continue }
    const n = Math.min(p.lanes - 1, laneOf(m, i) - p.first) // folded rows show one lane
    return n < 0 ? null : { y: p.y + n * p.laneH, h: p.laneH }
  }
  return null
}

/** How much of the trace a thread's outermost events cover. */
function activity(m, tracks) {
  let best = 0
  for (const t of tracks) {
    if (t.group === G.gpuAnnotation || t.group === G.annotation) { continue }
    const lo = m.laneStart[t.lane], hi = m.laneStart[t.lane + 1]
    best = Math.max(best, (m.cum[hi] - m.cum[lo]) / (m.span || 1))
  }
  return best
}

/** Steps have a row of their own; their lane would only say it again. */
function onlySteps(m, t) {
  if (t.group !== G.annotation && t.group !== G.gpuAnnotation) { return false }
  for (let i = m.laneStart[t.lane]; i < m.laneStart[t.lane + 1]; i++) {
    if (!m.names[m.name[i]].startsWith('ProfilerStep')) { return false }
  }
  return true
}

const blocksOf = new WeakMap()
/** The trace's threads in reading order: main, autograd, the rest of the CPU, then GPUs. */
export function blocks(m) {
  let out = blocksOf.get(m)
  if (out) { return out }
  const by = new Map()
  for (const t of m.tracks) {
    if (!by.has(t.thread)) { by.set(t.thread, []) }
    by.get(t.thread).push(t)
  }
  out = [...by].map(([id, tracks]) => {
    const th = m.threads[id]
    tracks.sort((a, b) => a.group - b.group)
    return { id, th, tracks, act: activity(m, tracks), overhead: tracks.every((t) => t.group === G.overhead) }
  })
  const rank = (b) => (b.th.main ? 0 : b.th.label.startsWith('autograd') ? 1 : b.th.gpu ? 3 : 2)
  out.sort((a, b) => rank(a) - rank(b) || (a.th.gpu ? a.th.device - b.th.device : 0) || b.act - a.act)
  for (const b of out) { b.quiet = !b.th.main && b.act < 0.01 }
  // A trace of one nearly idle GPU still opens on that GPU.
  const top = out.find((b) => b.th.gpu)
  if (top) { top.quiet = false }
  blocksOf.set(m, out)
  return out
}

/**
 * @param layers {name: shown}
 * @param folds {thread: folded}, where the user has chosen
 */
export function layout(m, layers, folds) {
  const rows = []
  let y = 0
  if (steps(m).length) {
    rows.push({ type: 'steps', key: 'steps', y, h: HEAD })
    y += HEAD + 3
  }
  // A line over each row but the first, and a heavier one where the GPU begins.
  let gpu = null
  const line = (onGpu) => {
    const section = gpu === false && onGpu
    if (section) { y += SECTION }
    const at = gpu === null ? null : { y: y - (section ? 9 : 4), section }
    gpu = onGpu
    return at
  }
  const counters = () => {
    for (const c of m.counters) {
      // What PyTorch reserved is the ceiling over what it allocated: one chart.
      if (c.name.endsWith(' memory reserved')) { continue }
      const of = /^(.* memory) allocated$/.exec(c.name)?.[1]
      const rule = line(gpu) // in whichever section is last
      rows.push({
        type: 'counter', rule, key: `c/${c.name}`, counter: c, label: of ?? c.name, y, h: COUNTER,
        ceiling: of ? m.counters.find((x) => x.name === `${of} reserved`) : null,
      })
      y += COUNTER + GAP
    }
  }
  for (const b of blocks(m)) {
    const tracks = b.tracks.filter((t) => LAYER_OF[t.group] === 'gpu' || layers[LAYER_OF[t.group]])
    if (!tracks.length) { continue }
    const folded = folds[b.id] ?? b.quiet
    const rule = line(!!b.th.gpu)
    const row = { type: 'thread', rule, key: b.id, label: b.th.label, folded, y, tracks: [] }
    if (folded) {
      const t = tracks.reduce((a, t2) => (t2.hi - t2.lo > a.hi - a.lo ? t2 : a))
      row.tracks.push({ track: t, first: t.lane, y, lanes: 1, laneH: FOLDED, label: '' })
      y += FOLDED
    } else {
      for (const t of tracks) {
        const skip = onlySteps(m, t) ? 1 : 0
        if (t.lanes === skip) { continue }
        row.tracks.push({ track: t, first: t.lane + skip, y, lanes: t.lanes - skip, laneH: LANE, label: GROUP_LABEL[t.group] })
        y += (t.lanes - skip) * LANE + 2
      }
    }
    row.h = y - row.y
    rows.push(row)
    y += folded ? 5 : GAP
  }
  if (layers.counters) { counters() } // mostly the GPU's
  return { rows, height: y + 8 }
}
