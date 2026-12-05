// Readers feed events into a Builder, one column per field and no object per
// event. part() hands over what it has, in order of time; parts of one file
// read separately are put together with merge(), and assemble.js makes the model.

import { K } from './kinds.js'

const BLOCK = 1 << 18
const MASK = BLOCK - 1

const COLS = {
  ts: Float64Array, dur: Float64Array, name: Uint32Array, thread: Uint32Array, kind: Uint8Array, ref: Uint32Array,
  argOff: Float64Array, argLen: Uint32Array,
}

export class Builder {
  constructor() {
    this.n = 0
    this.blocks = []
    this.names = []
    this.nameIds = new Map()
    this.isModule = []
    this.threads = [] // {pid, tid, name}
    this.threadIds = new Map() // pid -> Map(tid -> id)
    this.procLabels = new Map()
    this.counters = new Map()
    this.allocs = { bytes: [], device: [] } // a memory event's ref points in here, from 1
    // What waited for what in a CUDA graph. One points at where work ended, the other at
    // where the work that waited for it started: an id they share, thread, time; and again.
    this.waits = { from: [], to: [] }
    this.marks = [] // {name, ts, dur}: moments that belong to the trace, not to a thread
    this.tally = new Map() // every record in the file by what it was: nothing is dropped unsaid
    this.meta = {}
    this.warnings = []
    this.origin = null // microseconds every ts is stored relative to
    this.epochUs = null // what origin is on the wall clock, if the trace says
  }

  name(s) {
    let id = this.nameIds.get(s)
    if (id === undefined) {
      id = this.names.length
      this.nameIds.set(s, id)
      this.names.push(s)
      this.isModule.push(s.startsWith('nn.Module: '))
    }
    return id
  }

  thread(pid, tid) {
    let m = this.threadIds.get(pid)
    if (!m) { this.threadIds.set(pid, m = new Map()) }
    let id = m.get(tid)
    if (id === undefined) {
      id = this.threads.length
      m.set(tid, id)
      this.threads.push({ pid, tid, name: '' })
    }
    return id
  }

  /** ts and dur in microseconds, ts relative to origin. */
  push(thread, kind, name, ts, dur, ref, argOff, argLen) {
    const i = this.n++ & MASK
    if (i === 0) {
      this.blocks.push(Object.fromEntries(Object.entries(COLS).map(([k, T]) => [k, new T(BLOCK)])))
    }
    const b = this.blocks[this.blocks.length - 1]
    b.ts[i] = ts
    b.dur[i] = dur > 0 ? dur : 0
    b.name[i] = name
    b.thread[i] = thread
    b.kind[i] = kind === K.python && this.isModule[name] ? K.module : kind
    b.ref[i] = ref
    b.argOff[i] = argOff
    b.argLen[i] = argLen
  }

  /** Count records of the file, whether or not they end up as events. */
  saw(what, n = 1) { this.tally.set(what, (this.tally.get(what) ?? 0) + n) }

  /** A memory event's ref. Device -1 is the CPU. */
  alloc(bytes, device) {
    this.allocs.device.push(device)
    return this.allocs.bytes.push(bytes)
  }

  /** `side`: 'from' is what had to end (at ts), 'to' what could then start (at ts). */
  wait(side, id, thread, ts) { this.waits[side].push(id, thread, ts) }

  counter(name, unit, ts, value) {
    let c = this.counters.get(name)
    if (!c) { this.counters.set(name, c = { name, unit, ts: [], val: [] }) }
    c.ts.push(ts)
    c.val.push(value)
  }

  /** Everything collected, as plain data that can be sent between threads. */
  part() {
    const cols = {}
    for (const [k, T] of Object.entries(COLS)) {
      const all = cols[k] = new T(this.n)
      this.blocks.forEach((b, i) => { all.set(b[k].subarray(0, Math.min(BLOCK, this.n - i * BLOCK)), i * BLOCK); b[k] = null })
    }
    sortColumns(cols, this.n)
    const { n, names, threads, procLabels, counters, allocs, waits, marks, tally, meta, warnings, origin, epochUs } = this
    return { n, cols, names, threads, procLabels, counters, allocs, waits, marks, tally, meta, warnings, origin, epochUs }
  }
}

/**
 * Parts of one file, in order, as if it had been read in one go. They must
 * share an origin.
 */
export function merge(parts) {
  if (parts.length === 1) { return parts[0] }
  const b = new Builder()
  Object.assign(b, { origin: parts[0].origin, n: parts.reduce((s, p) => s + p.n, 0) })
  for (const p of parts) {
    const name = Uint32Array.from(p.names, (s) => b.name(s))
    const thread = Uint32Array.from(p.threads, (t) => {
      const id = b.thread(t.pid, t.tid)
      if (t.name) { b.threads[id].name = t.name } // the last to name it wins
      return id
    })
    const { cols } = p
    const allocs = b.allocs.bytes.length
    for (let i = 0; i < p.n; i++) {
      cols.name[i] = name[cols.name[i]]
      cols.thread[i] = thread[cols.thread[i]]
      if (allocs && cols.kind[i] === K.memory && cols.ref[i]) { cols.ref[i] += allocs }
    }
    for (const k of ['bytes', 'device']) { for (const v of p.allocs[k]) { b.allocs[k].push(v) } }
    for (const side of ['from', 'to']) {
      const w = p.waits[side]
      for (let i = 0; i < w.length; i += 3) { b.wait(side, w[i], thread[w[i + 1]], w[i + 2]) }
    }
    for (const c of p.counters.values()) { for (let i = 0; i < c.ts.length; i++) { b.counter(c.name, c.unit, c.ts[i], c.val[i]) } }
    for (const [k, v] of p.procLabels) { b.procLabels.set(k, v) }
    for (const [k, v] of p.tally) { b.saw(k, v) }
    b.marks.push(...p.marks)
    b.warnings.push(...p.warnings)
    Object.assign(b.meta, p.meta)
  }
  const from = interleave(parts.map((p) => p.cols.ts), b.n)
  const cols = {}
  for (const [k, T] of Object.entries(COLS)) {
    const all = cols[k] = new T(b.n)
    const src = parts.map((p) => p.cols[k]), next = parts.map(() => 0)
    for (let i = 0; i < b.n; i++) { const p = from[i]; all[i] = src[p][next[p]++] }
    for (const p of parts) { p.cols[k] = null }
  }
  return { ...b, cols }
}

/** Nanoseconds, so that events a rounding error apart are at the same time. */
export const ns = (us) => Math.round(us * 1000)

/** Which part each event of the whole comes from, given each part's sorted times. */
function interleave(times, n) {
  const from = new Uint16Array(n)
  const next = times.map(() => 0)
  const head = times.map((t) => (t.length ? ns(t[0]) : Infinity))
  for (let i = 0; i < n;) {
    let p = 0, q = -1 // the earliest, and the one after it; the first part wins a tie
    for (let k = 1; k < head.length; k++) {
      if (head[k] < head[p]) { q = p; p = k } else if (q < 0 || head[k] < head[q]) { q = k }
    }
    const t = times[p], limit = q < 0 ? Infinity : head[q]
    // Parts mostly do not overlap, so this takes long runs.
    do {
      from[i++] = p
      const k = ++next[p]
      head[p] = k < t.length ? ns(t[k]) : Infinity
    } while (head[p] < limit)
  }
  return from
}

function sortColumns(cols, n) {
  const { ts } = cols
  let sorted = true, min = Infinity, max = -Infinity
  for (let i = 0; i < n; i++) {
    if (ts[i] < min) { min = ts[i] }
    if (ts[i] > max) { max = ts[i] }
    if (i && ns(ts[i]) < ns(ts[i - 1])) { sorted = false }
  }
  if (sorted) { return }
  const base = ns(min)
  const order = sortByTime(ts, base, ns(max) - base)
  for (const k of Object.keys(COLS)) {
    const a = cols[k], b = new a.constructor(n)
    for (let i = 0; i < n; i++) { b[i] = a[order[i]] }
    cols[k] = b
  }
}

/** Ids in order of time; a stable radix sort, 16 bits at a time. */
function sortByTime(ts, base, max) {
  const n = ts.length
  let a = new Uint32Array(n), b = new Uint32Array(n)
  for (let i = 0; i < n; i++) { a[i] = i }
  const at = new Uint32Array(65537), word = new Uint32Array(n)
  for (let div = 1; div <= max; div *= 4294967296) {
    for (let i = 0; i < n; i++) { word[i] = (ns(ts[i]) - base) / div }
    for (let shift = 0; shift < 32 && div * 2 ** shift <= max; shift += 16) {
      at.fill(0)
      for (let i = 0; i < n; i++) { at[(word[i] >>> shift & 65535) + 1]++ }
      for (let d = 0; d < 65536; d++) { at[d + 1] += at[d] }
      for (let i = 0; i < n; i++) { const id = a[i]; b[at[word[id] >>> shift & 65535]++] = id }
      [a, b] = [b, a]
    }
  }
  return a
}

/**
 * An op's place in the autograd graph, packed into its `ref`: forward and
 * backward ops that belong together share a sequence number.
 */
export const packSeq = (seq, backward) => (seq >= 0 && seq < 2 ** 30 ? (seq + 1) * 2 + (backward ? 1 : 0) : 0)
