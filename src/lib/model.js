// Questions the views ask of a parsed trace. Events are numbered by lane, then
// time (see builder.js), so nearly all of these are binary searches.

import { bytes } from './format.js'
import { G, GROUP_OF, K, KIND_LABEL, isCommName, isGpuWork, isLaunch, isWaitName } from './kinds.js'
import { shortName } from './shortName.js'
import { readText } from './source.js'

/** First i in [lo, hi) with a[i] >= v. */
export function lowerBound(a, v, lo, hi) {
  while (lo < hi) {
    const m = (lo + hi) >>> 1
    if (a[m] < v) { lo = m + 1 } else { hi = m }
  }
  return lo
}

// Worked out once per trace, when first asked for.
const memo = new WeakMap()
function once(m, key, make) {
  let c = memo.get(m)
  if (!c) { memo.set(m, c = new Map()) }
  if (!c.has(key)) { c.set(key, make()) }
  return c.get(key)
}

export function short(m, i) {
  const b = m.kind[i] === K.memory && m.ref[i] ? m.allocBytes[m.ref[i] - 1] : 0
  if (b && isOutOfMemory(m, i)) { return `out of memory: ${bytes(b)} asked for` }
  return b ? `${b > 0 ? 'allocate' : 'free'} ${bytes(Math.abs(b))}` : shortId(m, m.name[i])
}

/** An allocation that failed. PyTorch records one when it raises OutOfMemoryError. */
export const isOutOfMemory = (m, i) => m.kind[i] === K.memory && m.names[m.name[i]] === '[OutOfMemory]'

/** Every failed allocation, in time order. */
export const outOfMemory = (m) => once(m, 'oom', () => {
  const out = []
  for (const t of m.tracks) {
    if (t.group !== G.memory) { continue }
    for (let i = t.lo; i < t.hi; i++) { if (isOutOfMemory(m, i)) { out.push(i) } }
  }
  return out.sort((a, b) => m.ts[a] - m.ts[b])
})
export function shortId(m, id) {
  const list = once(m, 'short', () => [])
  return (list[id] ??= shortName(m.names[id]))
}

/** The track an event is on, and how deep. */
export function trackOf(m, i) {
  let lo = 0, hi = m.tracks.length - 1
  while (lo < hi) {
    const k = (lo + hi + 1) >> 1
    if (m.tracks[k].lo <= i) { lo = k } else { hi = k - 1 }
  }
  return m.tracks[lo]
}
export function laneOf(m, i) {
  const t = trackOf(m, i)
  let l = t.lane
  while (m.laneStart[l + 1] <= i) { l++ }
  return l
}

/** The event running at `time` on a lane, or -1. `i`: the first to start at or after it. */
export function eventAt(m, lane, time, i = lowerBound(m.ts, time, m.laneStart[lane], m.laneStart[lane + 1])) {
  if (i < m.laneStart[lane + 1] && m.ts[i] === time) { return i }
  return i > m.laneStart[lane] && m.ts[i - 1] + m.dur[i - 1] >= time ? i - 1 : -1
}

/** What encloses event i on its own track, outermost first. */
export function parents(m, i) {
  const t = trackOf(m, i), lane = laneOf(m, i)
  const mid = m.ts[i] + m.dur[i] / 2
  const out = []
  for (let l = t.lane; l < lane; l++) {
    const e = eventAt(m, l, mid)
    if (e >= 0) { out.push(e) }
  }
  return out
}

/** Everything a thread was doing around event i, outermost first. */
export function context(m, i, groups) {
  const own = trackOf(m, i)
  const mid = m.ts[i] + m.dur[i] / 2
  const out = parents(m, i)
  for (const t of m.tracks) {
    if (t.thread !== own.thread || t.group === own.group || !groups.includes(t.group)) { continue }
    for (let l = t.lane; l < t.lane + t.lanes; l++) {
      const e = eventAt(m, l, mid)
      if (e >= 0 && m.dur[e] >= m.dur[i]) { out.push(e) }
    }
  }
  return out.sort((a, b) => m.dur[b] - m.dur[a])
}

// ---- links ------------------------------------------------------------------

/** correlation id -> the CPU call that has it. */
const launches = (m) => once(m, 'launches', () => {
  const out = new Map()
  for (const t of m.tracks) {
    if (t.group !== G.op) { continue }
    for (let i = t.lo; i < t.hi; i++) { if (m.ref[i] && isLaunch(m.kind[i])) { out.set(m.ref[i], i) } }
  }
  return out
})
/** correlation id -> GPU work, in time order. A CUDA graph launch has many. */
const launched = (m) => once(m, 'launched', () => {
  const out = new Map()
  for (const t of m.tracks) {
    if (t.group !== G.gpu) { continue }
    for (let i = t.lo; i < t.hi; i++) {
      const r = m.ref[i]
      if (!r) { continue }
      const a = out.get(r)
      if (a) { a.push(i) } else { out.set(r, [i]) }
    }
  }
  return out
})

/** External id -> the record_function range that has it. */
const ranges = (m) => once(m, 'ranges', () => {
  const out = new Map()
  for (const t of m.tracks) {
    if (t.group !== G.annotation) { continue }
    for (let i = t.lo; i < t.hi; i++) { if (m.ref[i]) { out.set(m.ref[i], i) } }
  }
  return out
})

/** The CPU call that started GPU event i, or the CPU range a GPU one mirrors, or -1. */
export const launchOf = (m, i) => (m.ref[i] ? (m.kind[i] === K.gpuAnnotation ? ranges(m) : launches(m)).get(m.ref[i]) ?? -1 : -1)

/**
 * What a GPU sync (Stream Wait Event, Event Sync) waited for, from its args:
 * the call that recorded the CUDA event, and the work that event follows, the
 * last queued before it on the stream it was recorded on (correlation ids go
 * up in the order calls are made). {record, work, stream}, either event -1 if
 * it is not in the trace; null if this is not such a sync.
 */
export function waitedFor(m, i, args) {
  const corr = args?.wait_on_cuda_event_record_corr_id
  if (m.kind[i] !== K.sync || !(corr >= 0)) { return null }
  const stream = args.wait_on_stream
  const { pid } = m.threads[trackOf(m, i).thread]
  let work = -1
  for (const t of m.tracks) {
    const th = m.threads[t.thread]
    if (t.group !== G.gpu || th.pid !== pid || th.tid !== stream) { continue }
    for (let j = t.lo; j < t.hi; j++) {
      if (m.ref[j] && m.ref[j] < corr && (work < 0 || m.ref[j] > m.ref[work])) { work = j }
    }
  }
  return { record: launches(m).get(corr) ?? -1, work, stream }
}

const NS = 0.0006 // half a nanosecond, and a little for rounding

/**
 * What a kernel in a CUDA graph ran after and before, as the graph says:
 * {after, before}, each event -> events.
 */
const order = (m) => once(m, 'order', () => {
  const out = { after: new Map(), before: new Map() }
  const gpu = new Map(m.tracks.filter((t) => t.group === G.gpu).map((t) => [t.thread, t]))
  const add = (map, k, v) => { if (map.has(k)) { map.get(k).push(v) } else { map.set(k, [v]) } }
  /** Events of a thread that start, or end, at `time`. */
  const at = (thread, time, end) => {
    const t = gpu.get(thread), found = []
    for (let l = t?.lane; l < t?.lane + t?.lanes; l++) {
      for (let i = lowerBound(m.ts, time + NS, m.laneStart[l], m.laneStart[l + 1]) - 1; i >= m.laneStart[l]; i--) {
        const x = end ? m.ts[i] + m.dur[i] : m.ts[i]
        if (x < time - NS) { break }
        if (x < time + NS) { found.push(i) }
      }
    }
    return found
  }
  const ended = new Map()
  for (let k = 0; k < m.waitFrom.length; k += 3) { add(ended, m.waitFrom[k], k) }
  for (let k = 0; k < m.waitTo.length; k += 3) {
    const to = at(m.waitTo[k + 1], m.waitTo[k + 2], false)
    for (const f of ended.get(m.waitTo[k]) ?? []) {
      const from = at(m.waitFrom[f + 1], m.waitFrom[f + 2], true)
      // Both are of one launch of the graph, so they have its correlation id.
      const i = to.find((x) => from.some((y) => y !== x && m.ref[y] === m.ref[x]))
      if (i === undefined) { continue }
      const j = from.find((y) => y !== i && m.ref[y] === m.ref[i])
      add(out.after, i, j)
      add(out.before, j, i)
    }
  }
  return out
})
export const ranAfter = (m, i) => order(m).after.get(i) ?? []
export const ranBefore = (m, i) => order(m).before.get(i) ?? []

/** GPU work started by event i or by anything running inside it. */
export function workOf(m, i) {
  if (isLaunch(m.kind[i])) { return launched(m).get(m.ref[i]) ?? [] }
  const t = trackOf(m, i)
  const end = m.ts[i] + m.dur[i]
  const out = []
  for (const u of m.tracks) {
    // An annotation or module covers whatever its thread's ops launched.
    if (u.thread !== t.thread || u.group !== G.op) { continue }
    for (let l = u.lane; l < u.lane + u.lanes; l++) {
      const stop = m.laneStart[l + 1]
      for (let j = lowerBound(m.ts, m.ts[i], m.laneStart[l], stop); j < stop && m.ts[j] < end; j++) {
        if (isLaunch(m.kind[j])) { out.push(...(launched(m).get(m.ref[j]) ?? [])) }
      }
    }
  }
  return out.sort((a, b) => m.ts[a] - m.ts[b])
}

/**
 * The forward op of a backward one, and the other way about, or -1. As Kineto
 * does it: of the ops sharing a sequence number, the forward one that started
 * last and the backward one that ended first.
 */
export function partnerOf(m, i) {
  if (m.kind[i] !== K.op || !m.ref[i]) { return -1 }
  const { fwd, bwd } = once(m, 'autograd', () => {
    const f = new Map(), b = new Map()
    for (const t of m.tracks) {
      if (t.group !== G.op) { continue }
      for (let j = t.lo; j < t.hi; j++) {
        if (m.kind[j] !== K.op || !m.ref[j]) { continue }
        const seq = m.ref[j] >>> 1
        if (m.ref[j] & 1) {
          const o = b.get(seq)
          if (o === undefined || m.ts[j] + m.dur[j] < m.ts[o] + m.dur[o]) { b.set(seq, j) }
        } else {
          const o = f.get(seq)
          if (o === undefined || m.ts[j] >= m.ts[o]) { f.set(seq, j) }
        }
      }
    }
    return { fwd: f, bwd: b }
  })
  const seq = m.ref[i] >>> 1
  const a = fwd.get(seq) ?? -1, b = bwd.get(seq) ?? -1
  if (a < 0 || b < 0) { return -1 }
  return i === b ? a : i === a ? b : -1
}

/** What was recorded with event i, read back from the trace file. */
export async function argsOf(m, i) {
  if (!m.argLen[i]) { return {} }
  const s = new TextDecoder().decode(await readText(m.args, m.argOff[i], m.argOff[i] + m.argLen[i]))
  try {
    return JSON.parse(s)
  } catch {
    // Kineto writes a bare nan or inf where a rate was divided by zero.
    try { return JSON.parse(s.replace(/:\s*(-?(?:nan|inf(?:inity)?))\b/gi, ':"$1"')) } catch { return { args: s } }
  }
}

// ---- GPU time ---------------------------------------------------------------

/** One entry per GPU: when it was running anything, as merged intervals. */
export const devices = (m) => once(m, 'devices', () => {
  const by = new Map()
  for (const t of m.tracks) {
    if (t.group !== G.gpu) { continue }
    const d = m.threads[t.thread].device
    if (!by.has(d)) { by.set(d, []) }
    by.get(d).push(t)
  }
  return [...by].sort((a, b) => a[0] - b[0]).map(([id, tracks]) => {
    const n = tracks.reduce((s, t) => s + t.hi - t.lo, 0)
    const ids = new Uint32Array(n)
    let k = 0
    for (const t of tracks) { for (let i = t.lo; i < t.hi; i++) { ids[k++] = i } }
    ids.sort((a, b) => m.ts[a] - m.ts[b])
    const start = [], end = []
    for (const i of ids) {
      const a = m.ts[i], b = a + m.dur[i], z = end.length - 1
      if (z >= 0 && a <= end[z]) { if (b > end[z]) { end[z] = b } } else { start.push(a); end.push(b) }
    }
    const cum = new Float64Array(start.length + 1)
    for (let i = 0; i < start.length; i++) { cum[i + 1] = cum[i] + end[i] - start[i] }
    return { id, start, end, cum }
  })
})

/** Microseconds a device was busy between a and b. */
export function busyIn(d, a, b) {
  const n = d.start.length
  const upTo = (t) => {
    const i = lowerBound(d.start, t, 0, n)
    return i === 0 ? 0 : d.cum[i] - Math.max(0, d.end[i - 1] - t)
  }
  return Math.max(0, upTo(b) - upTo(a))
}

/** ProfilerStep#N ranges, in order. */
export const steps = (m) => once(m, 'steps', () => {
  const out = []
  const num = m.names.map((s) => /^ProfilerStep[#*](\d+)$/.exec(s)?.[1])
  for (const t of m.tracks) {
    if (t.group !== G.annotation) { continue }
    for (let i = t.lo; i < t.hi; i++) {
      const s = num[m.name[i]]
      if (s !== undefined) { out.push({ step: Number(s), i, start: m.ts[i], end: m.ts[i] + m.dur[i] }) }
    }
  }
  return out.sort((a, b) => a.start - b.start)
})

/**
 * The longest stretches a GPU had nothing to run, each with what the busiest
 * explanation for it is: the innermost thing on the main thread that covers
 * most of the gap.
 */
export function idleGaps(m, device, limit = 12) {
  // Waiting for the first kernel, or after the last, is waiting too.
  const n = device.start.length
  const gaps = []
  for (let i = 0; i <= n; i++) {
    gaps.push({ start: i ? device.end[i - 1] : 0, end: i < n ? device.start[i] : m.span })
  }
  gaps.sort((a, b) => b.end - b.start - (a.end - a.start))
  return gaps.slice(0, limit).map((g) => ({ ...g, cause: causeOf(m, g) }))
}

function causeOf(m, g) {
  const len = g.end - g.start
  const step = new Set(steps(m).map((s) => s.i)) // covers everything, explains nothing
  let best = -1
  for (const t of m.tracks) {
    if (!m.threads[t.thread].main || t.group > G.op) { continue }
    for (let l = t.lane; l < t.lane + t.lanes; l++) {
      const stop = m.laneStart[l + 1]
      let i = lowerBound(m.ts, g.start, m.laneStart[l], stop)
      if (i > m.laneStart[l]) { i-- }
      for (; i < stop && m.ts[i] < g.end; i++) {
        const over = Math.min(g.end, m.ts[i] + m.dur[i]) - Math.max(g.start, m.ts[i])
        if (over >= len * 0.6 && !step.has(i) && (best < 0 || m.dur[i] < m.dur[best])) { best = i }
      }
    }
  }
  return best
}

// ---- tables -----------------------------------------------------------------

// The CPU-side tables, and which events each is made of.
export const TABLES = {
  ops: [K.op], calls: [K.runtime, K.driver], ranges: [K.annotation], modules: [K.module], python: [K.python],
}

/** Rows, by name id, of the events of `wanted` kinds that start within [a, b). */
function tally(m, tracks, wanted, a, b) {
  const by = []
  for (const t of tracks) {
    for (let i = t.lo; i < t.hi; i++) {
      if (!wanted[m.kind[i]] || m.ts[i] < a || m.ts[i] >= b) { continue }
      const id = m.name[i]
      const r = by[id] ??= { id, count: 0, total: 0, self: 0, max: 0, gpu: 0, mem: 0, cpuMem: 0, longest: -1 }
      r.count++
      r.total += m.dur[i]
      r.self += m.self[i]
      if (m.dur[i] >= r.max) { r.max = m.dur[i]; r.longest = i }
    }
  }
  return by
}
const finish = (by) => by.filter(Boolean).sort((x, y) => y.total - x.total)
const GPU_WORK = KIND_LABEL.map((_, k) => isGpuWork(k))

/** GPU work by name. An event counts, whole, if it starts within [a, b). */
export function kernelStats(m, a = 0, b = Infinity) {
  return finish(tally(m, m.tracks.filter((t) => t.group === G.gpu), GPU_WORK, a, b))
}

/**
 * CPU events of some kinds by name: their time, their time less what they
 * called, and the GPU time and net memory of everything done under them.
 * These are PyTorch's key_averages(), and are tested against it, except that
 * work under a call to itself is charged to a name once, not once per level.
 */
export function cpuStats(m, kinds, a = 0, b = Infinity) {
  const group = GROUP_OF[kinds[0]]
  const mine = m.tracks.filter((t) => t.group === group)
  const wanted = KIND_LABEL.map((_, k) => kinds.includes(k))
  const by = tally(m, mine, wanted, a, b)
  const seen = new Uint32Array(m.names.length) // the last charge each name took part in
  let turn = 0
  // What each lane answered last, and between which times that is the answer: the
  // next charge is usually there too, and Python can be 140 lanes deep.
  const lanes = m.laneStart.length
  const since = new Float64Array(lanes), until = new Float64Array(lanes), found = new Int32Array(lanes)
  const find = (l, time) => {
    if (time > since[l] && time < until[l]) { return found[l] }
    const lo = m.laneStart[l], hi = m.laneStart[l + 1]
    const i = lowerBound(m.ts, time, lo, hi)
    const e = found[l] = eventAt(m, l, time, i)
    const end = i > lo ? m.ts[i - 1] + m.dur[i - 1] : -Infinity
    const next = i < hi ? m.ts[i] : Infinity
    if (e === i) { since[l] = until[l] = time } else if (e < 0) { since[l] = end; until[l] = next } else { since[l] = m.ts[e]; until[l] = Math.min(end, next) }
    return e
  }
  const charge = (t, i, field, amount) => {
    turn++
    const mid = m.ts[i] + m.dur[i] / 2
    for (let l = t.lane; l < t.lane + t.lanes; l++) {
      const e = find(l, mid)
      if (e < 0 || !wanted[m.kind[e]] || m.ts[e] < a || m.ts[e] >= b || seen[m.name[e]] === turn) { continue }
      seen[m.name[e]] = turn
      by[m.name[e]][field] += amount
    }
  }
  const work = launched(m)
  const trackFor = new Map(mine.map((t) => [t.thread, t]))
  for (const u of m.tracks) {
    const t = trackFor.get(u.thread)
    if (!t || (u.group !== G.op && u.group !== G.memory)) { continue }
    for (let i = u.lo; i < u.hi; i++) {
      if (m.kind[i] === K.memory) {
        if (m.ref[i]) { charge(t, i, m.allocDevice[m.ref[i] - 1] < 0 ? 'cpuMem' : 'mem', m.allocBytes[m.ref[i] - 1]) }
      } else if (isLaunch(m.kind[i])) {
        const done = work.get(m.ref[i])
        if (done) { charge(t, i, 'gpu', done.reduce((s, g) => s + m.dur[g], 0)) }
      }
    }
  }
  return finish(by)
}

/** Microseconds of GPU time by what it went on. */
export function gpuMix(m) {
  const out = { compute: 0, comm: 0, memory: 0 }
  const comm = once(m, 'comm', () => m.names.map(isCommName))
  for (const t of m.tracks) {
    if (t.group !== G.gpu) { continue }
    for (let i = t.lo; i < t.hi; i++) {
      out[m.kind[i] === K.memcpy || m.kind[i] === K.memset ? 'memory' : comm[m.name[i]] ? 'comm' : 'compute'] += m.dur[i]
    }
  }
  return out
}

/** Microseconds the main thread spent standing still for the GPU. */
export function waitTime(m) {
  const wait = once(m, 'wait', () => m.names.map(isWaitName))
  let us = 0
  for (const t of m.tracks) {
    if (t.group !== G.op || !m.threads[t.thread].main) { continue }
    for (let i = t.lo; i < t.hi; i++) {
      // A driver wait inside a runtime one is the same wait.
      if (isLaunch(m.kind[i]) && wait[m.name[i]] && !parents(m, i).some((e) => wait[m.name[e]])) { us += m.dur[i] }
    }
  }
  return us
}

/** Which names contain `q`, in full or as shown: a flag per name, or null for no search. */
export function matching(m, q) {
  const s = q.trim().toLowerCase()
  return s ? Uint8Array.from(m.names, (n, id) => (n.toLowerCase().includes(s) || shortId(m, id).toLowerCase().includes(s) ? 1 : 0)) : null
}

/** Ids of events with a matching name, in lane order. */
export function search(m, q) {
  const hit = matching(m, q)
  if (!hit) { return null }
  let n = 0
  for (let i = 0; i < m.n; i++) { n += hit[m.name[i]] }
  const out = new Uint32Array(n)
  for (let i = 0, k = 0; i < m.n; i++) { if (hit[m.name[i]]) { out[k++] = i } }
  return out
}
