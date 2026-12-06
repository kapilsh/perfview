// A streaming reader for Chrome trace JSON as Kineto and cuspy write it.
//
// It works on bytes and never builds an object per event: fields go straight
// into the Builder's columns, names are interned by their bytes, and `args`
// is remembered only as a place in the file, to be parsed if the event is
// clicked. Two args are read on the way past, because links depend on them:
// the correlation id, and an op's autograd sequence number.

import { K, kindOf } from './kinds.js'
import { packSeq } from './builder.js'
import { concat } from './source.js'

const text = new TextDecoder()
const DEPENDENCY = 2 ** 40 // flows with ids from here on join the nodes of a CUDA graph
const RANGES = new Set([K.annotation, K.gpuAnnotation]) // a range and its GPU side share an External id

export class ChromeParser {
  /** @param [at] where in the file this starts, if inside the event list */
  constructor(builder, at = 0) {
    this.b = builder
    this.state = at ? 'events' : 'head'
    this.buf = new Uint8Array(0)
    this.end = 0
    this.off = at // where buf[0] is in the (decompressed) file
    this.ids = new ByteIds(builder)
    this.kinds = new Map()
    this.others = new Map() // phases there is no place for
    this.lastPid = undefined
    this.lastTid = undefined
    this.lastThread = 0
  }

  push(chunk) {
    this.buf = this.buf.length ? concat([this.buf, chunk]) : chunk
    this.end = this.buf.length
    let p = 0
    if (this.state === 'head') { p = this.head() }
    if (this.state === 'events') { p = this.events(p) }
    this.buf = this.buf.subarray(p)
    this.end = this.buf.length
    this.off += p
  }

  /** Is everything so far whole events, with more to come? */
  between() { return this.state === 'events' && this.ws(0) === this.end }

  /** The last part ends the file; the others must have ended between() events. */
  finish(last = true) {
    for (const c of this.kinds.values()) { if (c.n) { this.b.saw(c.cat, c.n) } }
    for (const [ph, n] of this.others) { this.b.saw(`"${ph}" events`, n) }
    if (!last) { return }
    if (this.state === 'tail') {
      // Anything after the events (traceName, and metadata some writers put last).
      try {
        const s = text.decode(this.buf).replace(/^\s*,/, '')
        if (s.trim().length > 1) { Object.assign(this.b.meta, JSON.parse(`{${s}`)) }
      } catch { /* optional */ }
    } else if (this.state === 'events') {
      this.b.warnings.push('The file ends in the middle of the event list, so the trace is cut short.')
    } else {
      throw new Error('no "traceEvents" in this JSON, so it is not a profiler trace')
    }
  }

  head() {
    const { buf } = this
    let p = this.ws(buf[0] === 0xef ? 3 : 0)
    if (buf[p] === 91) { this.state = 'events'; return p + 1 }
    p++
    for (;;) {
      p = this.ws(p)
      const keyAt = p
      if (p >= this.end) { return 0 }
      if (buf[p] === 125) { throw new Error('no "traceEvents" in this JSON, so it is not a profiler trace') }
      const q = this.string(p)
      if (q < 0) { return 0 }
      const key = text.decode(buf.subarray(p + 1, q - 1))
      p = this.ws(q)
      p = this.ws(p + 1)
      if (p >= this.end) { return 0 }
      if (key === 'traceEvents') {
        try {
          const s = text.decode(buf.subarray(0, keyAt)).replace(/,\s*$/, '')
          Object.assign(this.b.meta, JSON.parse(`${s}}`))
        } catch { /* metadata is a nicety */ }
        this.state = 'events'
        return p + 1
      }
      p = this.value(p)
      if (p < 0) { return 0 }
    }
  }

  events(p) {
    const { buf, end } = this
    for (;;) {
      while (p < end && (buf[p] <= 32 || buf[p] === 44)) { p++ }
      if (p >= end) { return p }
      if (buf[p] === 93) { this.state = 'tail'; return p + 1 }
      const q = this.event(p)
      if (q < 0) { return p } // cut off: wait for the rest
      p = q
    }
  }

  ws(p) {
    const { buf, end } = this
    while (p < end && (buf[p] <= 32 || buf[p] === 44)) { p++ }
    return p
  }

  /** Past the string starting at p, or -1 if it runs off the end. */
  string(p) {
    const { buf, end } = this
    for (p++; p < end; p++) {
      const c = buf[p]
      if (c === 34) { return p + 1 }
      if (c === 92) { p++ }
    }
    return -1
  }

  /** Past the value starting at p, or -1. */
  value(p) {
    const { buf, end } = this
    const c = buf[p]
    if (c === 34) { return this.string(p) }
    if (c === 123 || c === 91) {
      let depth = 0
      while (p < end) {
        const d = buf[p]
        if (d === 34) {
          p = this.string(p)
          if (p < 0) { return -1 }
          continue
        }
        if (d === 123 || d === 91) { depth++ } else if (d === 125 || d === 93) { if (--depth === 0) { return p + 1 } }
        p++
      }
      return -1
    }
    while (p < end && buf[p] !== 44 && buf[p] !== 125 && buf[p] !== 93 && buf[p] > 32) { p++ }
    return p < end ? p : -1
  }

  /** A number (or a string, for pids like "Spans"), as a value. */
  scalar(p, q) {
    const { buf } = this
    if (buf[p] === 34) { return text.decode(buf.subarray(p + 1, q - 1)) }
    let v = 0, i = p
    const neg = buf[p] === 45
    if (neg) { i++ }
    for (; i < q; i++) {
      const d = buf[i] - 48
      if (d < 0 || d > 9) { return Number(text.decode(buf.subarray(p, q))) }
      v = v * 10 + d
    }
    return neg ? -v : v
  }

  /**
   * A timestamp less the origin. Whole and fractional microseconds are kept
   * apart until the origin is gone: epoch microseconds with three decimals do
   * not fit in a double.
   *
   * Past three decimals the writer printed a double (cuspy's JSON does, for
   * GPU annotations), and the digits are only its shortest spelling: 0.7295
   * is 0.72949... and 729 ns, as in the .pftrace of the same capture. So such
   * a time is read as that double, to the nanosecond, as Perfetto reads it.
   */
  time(p, q) {
    const { buf, b } = this
    let whole = 0, frac = 0, unit = 1, i = p
    const neg = buf[p] === 45
    if (neg) { i++ }
    for (; i < q && buf[i] !== 46; i++) {
      const d = buf[i] - 48
      if (d < 0 || d > 9) { whole = Math.abs(Number(text.decode(buf.subarray(p, q)))); frac = 0; i = q; break }
      whole = whole * 10 + d
    }
    for (i++; i < q; i++) {
      const d = buf[i] - 48
      if (d < 0 || d > 9) { whole = Math.abs(Number(text.decode(buf.subarray(p, q)))); frac = 0; unit = 1; break } // 1.5e6
      frac = frac * 10 + d
      unit *= 10
    }
    if (unit > 1000) {
      const v = Math.abs(Number(text.decode(buf.subarray(p, q))))
      whole = Math.floor(v)
      frac = Math.round((v - whole) * 1000) // exact: taking the whole part off a double loses nothing
      unit = 1000
    }
    if (b.origin === null) { b.origin = neg ? -whole : whole }
    return neg ? -whole - b.origin - frac / unit : whole - b.origin + frac / unit
  }

  event(p) {
    const { buf, end, b } = this
    if (buf[p] !== 123) { return this.value(p) }
    p++
    let ph = 0, pid = 0, tid = 0, dur = 0, ref = 0
    let id0 = 0, id1 = 0, cat0 = 0, cat1 = 0, name0 = 0, name1 = 0, ts0 = 0, ts1 = 0, arg0 = 0, arg1 = 0
    for (;;) {
      while (p < end && (buf[p] <= 32 || buf[p] === 44)) { p++ }
      if (p >= end) { return -1 }
      if (buf[p] === 125) { p++; break }
      const k = p + 1
      p = this.string(p)
      if (p < 0) { return -1 }
      const len = p - 1 - k
      while (p < end && (buf[p] <= 32 || buf[p] === 58)) { p++ }
      if (p >= end) { return -1 }
      const v = p
      const c = buf[k]
      p = this.value(p)
      if (p < 0) { return -1 }
      if (len === 2) {
        if (c === 112) { ph = buf[v + 1] } else if (c === 116) { ts0 = v; ts1 = p } else if (c === 105) { id0 = v; id1 = p } // ph, ts, id
      } else if (len === 3) {
        if (c === 112) { pid = this.scalar(v, p) } else if (c === 116) { tid = this.scalar(v, p) } // pid, tid
        else if (c === 99) { cat0 = v + 1; cat1 = p - 1 } else if (c === 100) { dur = this.scalar(v, p) } // cat, dur
      } else if (len === 4) {
        if (c === 110) { name0 = v + 1; name1 = p - 1 } else if (c === 97) { arg0 = v; arg1 = p } // name, args
      }
    }

    if (ph === 88) { // X
      const cat = this.kind(cat0, cat1)
      cat.n++
      const kind = cat.kind
      const ts = this.time(ts0, ts1)
      if (kind === -1) { b.marks.push({ name: text.decode(buf.subarray(name0, name1)), ts, dur }); return p }
      if (arg0 && kind !== K.python) { ref = this.ref(arg0 + 1, arg1, kind) }
      b.push(this.thread(pid, tid), kind, this.ids.get(buf, name0, name1), ts, dur, ref, arg0 && this.off + arg0, arg1 - arg0)
    } else if (ph === 77) { // M
      b.saw('names and sort order')
      this.metadata(text.decode(buf.subarray(name0, name1)), pid, tid, this.json(arg0, arg1))
    } else if (ph === 105 || ph === 73) { // i
      this.instant(this.kind(cat0, cat1), pid, tid, text.decode(buf.subarray(name0, name1)), this.time(ts0, ts1), arg0, arg1)
    } else if (ph === 67) { // C
      b.saw('counter samples')
      const a = this.json(arg0, arg1) ?? {}
      const ts = this.time(ts0, ts1)
      // cuspy names every GPU's counters the same and tells them apart by pid.
      const gpu = /^GPU \d+/.exec(pid)?.[0]
      const label = [gpu, text.decode(buf.subarray(name0, name1))].filter(Boolean).join(' ')
      for (const [k, v] of Object.entries(a)) {
        if (typeof v === 'number') { b.counter(Object.keys(a).length > 1 ? `${label} ${k}` : label, '', ts, v) }
      }
    } else if (ph === 115 || ph === 102 || ph === 116) { // s, f, t
      const id = id1 - id0 > 12 ? this.scalar(id0, id1) : 0
      if (id >= DEPENDENCY && this.kind(cat0, cat1).cat === 'ac2g') {
        b.saw('graph dependencies')
        b.wait(ph === 115 ? 'from' : 'to', id, this.thread(pid, tid), this.time(ts0, ts1))
      } else { this.kind(cat0, cat1).n++ } // redrawn from the ids they were made from
    } else {
      const what = String.fromCharCode(ph)
      this.others.set(what, (this.others.get(what) ?? 0) + 1)
    }
    return p
  }

  instant(cat, pid, tid, name, ts, arg0, arg1) {
    const { b } = this
    if (cat.kind !== K.memory) {
      b.saw('moments')
      b.marks.push({ name, ts, dur: 0 })
      return
    }
    cat.n++
    const a = this.json(arg0, arg1) ?? {}
    const gpu = a['Device Type'] === 0 ? -1 : a['Device Id'] ?? -1 // type 0 is the CPU allocator
    const ref = a.Bytes === undefined ? 0 : b.alloc(a.Bytes, gpu)
    b.push(this.thread(pid, tid), K.memory, b.name(name), ts, 0, ref, arg0 && this.off + arg0, arg1 - arg0)
    if (gpu >= 0 && a['Total Allocated'] !== undefined) {
      b.counter(`GPU ${gpu} memory reserved`, 'bytes', ts, a['Total Reserved'])
      b.counter(`GPU ${gpu} memory allocated`, 'bytes', ts, a['Total Allocated'])
    }
  }

  /** The id that ties an event to its counterpart; p is just inside args. */
  ref(p, end, kind) {
    const { buf } = this
    let seq = -1, bwd = false
    while (p < end) {
      while (p < end && (buf[p] <= 32 || buf[p] === 44)) { p++ }
      if (buf[p] === 125 || p >= end) { break }
      const k = p + 1
      p = this.string(p)
      if (p < 0) { break }
      const len = p - 1 - k
      while (buf[p] <= 32 || buf[p] === 58) { p++ }
      const v = p
      p = this.value(p)
      if (p < 0) { break }
      if (len === 11 && buf[k] === 69 && RANGES.has(kind)) { return this.scalar(v, p) >>> 0 } // External id
      if (len === 11 && buf[k] === 99 && buf[k + 2] === 114) { return this.scalar(v, p) >>> 0 } // correlation
      if (len === 15 && buf[k] === 83 && buf[k + 1] === 101) { seq = this.scalar(v, p) } // Sequence number
      if (len === 13 && buf[k] === 70 && buf[k + 1] === 119) { bwd = this.scalar(v, p) > 0 } // Fwd thread id
    }
    return packSeq(seq, bwd)
  }

  json(p, q) {
    if (!p) { return null }
    try { return JSON.parse(text.decode(this.buf.subarray(p, q))) } catch { return null }
  }

  kind(p, q) {
    const { buf } = this
    let h = q - p
    for (let i = p; i < q; i++) { h = Math.imul(h, 31) + buf[i] | 0 }
    let k = this.kinds.get(h)
    if (k === undefined) {
      const cat = text.decode(buf.subarray(p, q))
      this.kinds.set(h, k = { cat, kind: cat === 'Trace' ? -1 : kindOf(cat), n: 0 })
    }
    return k
  }

  thread(pid, tid) {
    if (pid !== this.lastPid || tid !== this.lastTid) {
      this.lastThread = this.b.thread(pid, tid)
      this.lastPid = pid
      this.lastTid = tid
    }
    return this.lastThread
  }

  metadata(what, pid, tid, a) {
    if (!a) { return }
    if (what === 'thread_name') {
      this.b.threads[this.b.thread(pid, tid)].name = String(a.name ?? '')
    } else if (what === 'process_labels') { this.b.procLabels.set(pid, String(a.labels ?? '')) }
  }
}

/** Name ids looked up by raw bytes, so a repeated name is never decoded twice. */
class ByteIds {
  constructor(builder) {
    this.b = builder
    this.mask = (1 << 16) - 1
    this.slots = new Int32Array(this.mask + 1).fill(-1)
    this.hashes = []
    this.bytes = []
    this.ids = []
  }

  get(buf, p, q) {
    let h = 0x811c9dc5
    for (let i = p; i < q; i++) { h = Math.imul(h ^ buf[i], 0x01000193) }
    h ^= h >>> 15
    const n = q - p
    for (let s = h & this.mask; ; s = (s + 1) & this.mask) {
      const e = this.slots[s]
      if (e === -1) { return this.add(buf, p, q, h, s) }
      if (this.hashes[e] !== h) { continue }
      const known = this.bytes[e]
      if (known.length !== n) { continue }
      let i = 0
      while (i < n && known[i] === buf[p + i]) { i++ }
      if (i === n) { return this.ids[e] }
    }
  }

  add(buf, p, q, h, slot) {
    const raw = buf.slice(p, q)
    let s = text.decode(raw)
    if (s.includes('\\')) { try { s = JSON.parse(`"${s}"`) } catch { /* keep it as written */ } }
    const e = this.ids.length
    this.slots[slot] = e
    this.hashes.push(h)
    this.bytes.push(raw)
    this.ids.push(this.b.name(s))
    if (e * 2 > this.mask) { this.grow() }
    return this.ids[e]
  }

  grow() {
    this.mask = this.mask * 2 + 1
    this.slots = new Int32Array(this.mask + 1).fill(-1)
    this.hashes.forEach((h, e) => {
      let s = h & this.mask
      while (this.slots[s] !== -1) { s = (s + 1) & this.mask }
      this.slots[s] = e
    })
  }
}
