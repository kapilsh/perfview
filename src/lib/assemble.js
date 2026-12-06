// What a Builder collected, turned into the model every view reads: plain typed
// arrays, sorted so each *lane* (one depth of one stack of one thread) is a
// contiguous run of events that do not overlap.
//
// That ordering is what keeps a nine-million-event trace interactive. Whatever
// is at a time on a lane is a binary search; so is the parent of an event (the
// lane above, same time), and so is how busy a lane was over any interval
// (`cum` is a running total of durations).

import { ns } from './builder.js'
import { K, G, GROUP_OF, N_GROUPS, isLaunch } from './kinds.js'

export function assemble(part) {
  const { n, cols } = part
  if (n === 0) { throw new Error('the trace has no events in it') }

  let t0 = Infinity, t1 = -Infinity
  for (let i = 0; i < n; i++) {
    const t = cols.ts[i], e = t + cols.dur[i]
    if (t < t0) { t0 = t }
    if (e > t1) { t1 = e }
  }

  const adopted = adoptOrphans(part)
  if (adopted) {
    part.warnings.push(`${adopted} CUDA calls were recorded under an unknown thread. They are shown on the one thread whose ops they fit.`)
  }

  // Events arrive in order of time; sorting by track is stable, so within a
  // track they stay in it.
  const key = (id) => ns(cols.ts[id])
  let order = new Uint32Array(n)
  for (let i = 0; i < n; i++) { order[i] = i }
  const trackKey = new Uint32Array(n)
  for (let i = 0; i < n; i++) { trackKey[i] = cols.thread[i] * N_GROUPS + GROUP_OF[cols.kind[i]] }
  const nKeys = part.threads.length * N_GROUPS
  const trackAt = new Uint32Array(nKeys + 1)
  order = countingSort(order, trackKey, nKeys, trackAt)

  // Where two events start together the parent has to come first: the longer
  // one, or by kind (an op contains the CUDA call it makes), or as recorded.
  const rank = [2, 0, 1, 1, 3, 4, 1, 1, 1, 0, 2, 2, 2, 1, 5]
  const before = (a, b) => cols.dur[b] - cols.dur[a] || rank[cols.kind[a]] - rank[cols.kind[b]] || a - b
  for (let i = 1; i < n; i++) {
    const id = order[i]
    let j = i
    while (j > 0 && trackKey[order[j - 1]] === trackKey[id] && key(order[j - 1]) === key(id) && before(id, order[j - 1]) < 0) {
      order[j] = order[j - 1]
      j--
    }
    order[j] = id
  }

  // Older Kineto rounds to whole microseconds, so a child can appear to end
  // up to one after its parent. That is rounding, not an overlap.
  let whole = true
  for (let i = 0; i < Math.min(n, 2000) && whole; i++) { whole = Number.isInteger(cols.dur[i]) }
  const eps = whole ? 1.001 : 0.0011

  // Depth: one below the deepest event still running. Self time: duration
  // less what ran directly underneath.
  //
  // GPU work does not nest: on one stream a kernel can start before the last
  // one ends (programmatic dependent launch), and a stack would put each such
  // kernel a lane deeper than the one before, 29 deep for one decode step of a
  // megakernel. There, work goes in the first lane free when it starts.
  const depth = new Uint16Array(n)
  const self = new Float32Array(n)
  const tracks = []
  let laneBase = 0
  const laneOfEvent = new Uint32Array(n)
  for (let k = 0; k < nKeys; k++) {
    const lo = trackAt[k], hi = trackAt[k + 1]
    if (lo === hi) { continue }
    const ends = [], ids = [], own = []
    let sp = 0, max = 0
    if (k % N_GROUPS === G.gpu) {
      for (let i = lo; i < hi; i++) {
        const id = order[i]
        const t = cols.ts[id]
        let l = 0
        while (l < ends.length && ends[l] > t + 1e-6) { l++ }
        depth[id] = l
        ends[l] = t + cols.dur[id]
        self[id] = cols.dur[id]
      }
      max = ends.length
    } else {
      for (let i = lo; i < hi; i++) {
        const id = order[i]
        const t = cols.ts[id], d = cols.dur[id]
        while (sp > 0 && ends[sp - 1] <= t + 1e-6) { sp--; self[ids[sp]] = Math.max(0, own[sp]) }
        let end = t + d
        if (sp > 0) {
          if (end > ends[sp - 1] && end <= ends[sp - 1] + eps) { end = ends[sp - 1] }
          own[sp - 1] -= Math.min(end, ends[sp - 1]) - t
        }
        depth[id] = sp
        ends[sp] = end
        ids[sp] = id
        own[sp] = d
        sp++
        if (sp > max) { max = sp }
      }
      while (sp > 0) { sp--; self[ids[sp]] = Math.max(0, own[sp]) }
    }
    for (let i = lo; i < hi; i++) { laneOfEvent[order[i]] = laneBase + depth[order[i]] }
    tracks.push({ thread: (k / N_GROUPS) | 0, group: k % N_GROUPS, lane: laneBase, lanes: max, lo, hi })
    laneBase += max
  }
  const laneStart = new Uint32Array(laneBase + 1)
  order = countingSort(order, laneOfEvent, laneBase, laneStart)

  // `order` is now the events' final order. Their order in time, in those terms:
  const byTime = new Uint32Array(n)
  for (let i = 0; i < n; i++) { byTime[order[i]] = i }
  for (let i = 1; i < n; i++) { // parents before what they started with
    const id = byTime[i]
    let j = i
    while (j > 0 && byTime[j - 1] > id && key(order[byTime[j - 1]]) === key(order[id])) { byTime[j] = byTime[j - 1]; j-- }
    byTime[j] = id
  }

  const take = (col) => {
    const from = cols[col], out = new from.constructor(n)
    for (let i = 0; i < n; i++) { out[i] = from[order[i]] }
    cols[col] = null // let it go before the next one is made
    return out
  }
  const ts = take('ts')
  for (let i = 0; i < n; i++) { ts[i] -= t0 }
  const dur = take('dur')
  const cum = new Float64Array(n + 1)
  for (let i = 0; i < n; i++) { cum[i + 1] = cum[i] + dur[i] }
  const selfOut = new Float32Array(n)
  for (let i = 0; i < n; i++) { selfOut[i] = self[order[i]] }

  const model = {
    n, span: Math.max(1, t1 - t0), ts, dur, cum, self: selfOut, byTime,
    name: take('name'), kind: take('kind'), ref: take('ref'),
    argOff: take('argOff'), argLen: take('argLen'),
    names: part.names, threads: part.threads, tracks, laneStart,
    wallStart: part.epochUs == null ? null : part.epochUs + t0,
    counters: [...part.counters.values()].map((c) => sortedCounter(c, t0)),
    allocBytes: Float64Array.from(part.allocs.bytes), allocDevice: Int16Array.from(part.allocs.device),
    waitFrom: waitsFrom(part.waits.from, t0), waitTo: waitsFrom(part.waits.to, t0),
    marks: part.marks.map((x) => ({ ...x, ts: x.ts - t0 })),
    meta: part.meta, warnings: part.warnings, tally: [...part.tally],
  }
  describeThreads(model, part.procLabels)
  return model
}

/**
 * cuspy files the CUDA calls of threads it does not know (autograd's) under
 * the raw pthread id, on a thread of their own with nothing
 * around them -- which would leave every matmul without the op that launched
 * it. When only one real thread was inside an op for all of them that were made
 * in one, they are its calls. (Between ops there is no telling, nor a need to:
 * Kineto, which knows, puts those on the same thread.)
 */
function adoptOrphans({ n, cols, threads }) {
  const has = threads.map(() => 0) // 1: only launches, 2: has ops, 4: has anything else
  for (let i = 0; i < n; i++) {
    const k = cols.kind[i]
    has[cols.thread[i]] |= isLaunch(k) ? 1 : k === K.op ? 2 : 4
  }
  const orphans = has.flatMap((h, t) => (h === 1 ? [t] : []))
  if (!orphans.length) { return 0 }
  let adopted = 0
  const spans = new Map() // thread -> [[start, end]] of its ops, merged
  for (let i = 0; i < n; i++) {
    const t = cols.thread[i]
    if (cols.kind[i] !== K.op) { continue }
    if (!spans.has(t)) { spans.set(t, []) }
    spans.get(t).push([cols.ts[i], cols.ts[i] + cols.dur[i]])
  }
  for (const [t, list] of spans) {
    list.sort((a, b) => a[0] - b[0])
    const out = []
    for (const s of list) {
      const last = out[out.length - 1]
      if (last && s[0] <= last[1]) { last[1] = Math.max(last[1], s[1]) } else { out.push(s) }
    }
    spans.set(t, out)
  }
  const inside = (list, a, b) => {
    let lo = 0, hi = list.length
    while (lo < hi) { const m = (lo + hi) >> 1; if (list[m][0] <= a + 0.01) { lo = m + 1 } else { hi = m } }
    return lo > 0 && list[lo - 1][1] >= b - 0.01
  }
  const calls = new Map(orphans.map((t) => [t, []]))
  for (let i = 0; i < n; i++) { calls.get(cols.thread[i])?.push(i) }
  for (const [t, ids] of calls) {
    const near = [...spans].filter(([h]) => threads[h].pid === threads[t].pid)
    const holds = ([, list], i) => inside(list, cols.ts[i], cols.ts[i] + cols.dur[i])
    const inOps = ids.filter((i) => near.some((h) => holds(h, i)))
    const homes = inOps.length ? near.filter((h) => inOps.every((i) => holds(h, i))) : []
    if (homes.length !== 1) { continue }
    for (const i of ids) { cols.thread[i] = homes[0][0] }
    adopted += ids.length
  }
  return adopted
}

function sortedCounter(c, t0) {
  const idx = c.ts.map((_, i) => i).sort((a, b) => c.ts[a] - c.ts[b])
  return {
    name: c.name, unit: c.unit,
    ts: Float64Array.from(idx, (i) => c.ts[i] - t0), val: Float64Array.from(idx, (i) => c.val[i]),
  }
}

const waitsFrom = (flat, t0) => Float64Array.from(flat, (v, i) => (i % 3 === 2 ? v - t0 : v))

/** Stable; fills `start` (length keys + 1) with where each key's run begins. */
function countingSort(order, key, keys, start) {
  for (let i = 0; i < order.length; i++) { start[key[order[i]] + 1]++ }
  for (let k = 0; k < keys; k++) { start[k + 1] += start[k] }
  const at = start.slice(0, keys)
  const out = new Uint32Array(order.length)
  for (let i = 0; i < order.length; i++) { const id = order[i]; out[at[key[id]]++] = id }
  return out
}

/** Give each thread a role and a name a person would use. */
function describeThreads(m, procLabels) {
  const info = m.threads.map(() => ({ gpu: false, ops: 0, autograd: 0 }))
  const evaluates = m.names.map((s) => s.startsWith('autograd::engine::evaluate_function'))
  for (const t of m.tracks) {
    const x = info[t.thread]
    if (t.group === G.gpu || t.group === G.gpuAnnotation || t.group === G.sync) { x.gpu = true }
    if (t.group === G.op) {
      x.ops = m.laneStart[t.lane + 1] - m.laneStart[t.lane]
      for (let i = m.laneStart[t.lane]; i < m.laneStart[t.lane + 1]; i++) { if (evaluates[m.name[i]]) { x.autograd++ } }
    }
  }
  m.threads.forEach((t, i) => {
    const x = info[i]
    t.gpu = x.gpu
    if (x.gpu) {
      t.device = Number(t.pid)
      t.label = `GPU ${t.pid} · ${t.name.replace(/^\[\d+\]\s*/, '').trim() || `stream ${t.tid}`}`
      return
    }
    const given = /\(([^)]+)\)\s*$/.exec(t.name)?.[1]
    const main = t.pid === t.tid
    const what = main ? 'main thread' : x.autograd > x.ops / 2 ? 'autograd' : given && given !== 'python' ? given : t.pid === -1 ? 'profiler overhead' : 'thread'
    t.main = main
    t.label = main || t.pid === -1 ? what : `${what} ${t.tid}`
  })
  // The number is only worth its space when it tells two threads apart.
  const same = (f) => m.threads.filter(f).length
  for (const t of m.threads) {
    if (t.main && same((x) => x.main) > 1) { t.label = `main thread ${t.pid}` }
    if (t.label.startsWith('autograd') && same((x) => x.label.startsWith('autograd')) === 1) { t.label = 'autograd' }
  }
  for (const t of m.threads) { t.process = procLabels.get(t.pid) ?? '' }
}
