// A reader for Perfetto's protobuf traces, as cuspy writes them (the encoder
// is torch/csrc/profiler/cuspy/cuspy_pftrace.cpp): CPU slices are TrackEvents,
// GPU work is GpuRenderStageEvents, power and clocks are GpuCounterEvents.
//
// Args are written back out as JSON text, so a clicked event's details come
// from the same place whichever format the trace was in.

import { K, KIND_LABEL, kindOf } from './kinds.js'
import { packSeq } from './builder.js'

const text = new TextDecoder()
const RANGES = new Set([K.annotation, K.gpuAnnotation])

/** A cursor over protobuf fields. After next(): field, wire, and num or [at, stop). */
class Msg {
  constructor(buf, at = 0, stop = buf.length) {
    this.buf = buf
    this.p = at
    this.stop = stop
    this.field = 0
    this.num = 0
    this.wire = 0
    this.at = 0
    this.to = 0
  }

  // Values past 2^53 (track uuids, epoch nanoseconds) come back as BigInt:
  // uuids that differ only in their low bits must stay different.
  varint() {
    const { buf } = this
    let v = 0, mul = 1
    for (let i = 0; i < 7; i++) {
      const c = buf[this.p++]
      v += (c & 127) * mul
      if (c < 128) { return v }
      mul *= 128
    }
    let big = BigInt(v), shift = 49n
    for (;;) {
      const c = buf[this.p++]
      big |= BigInt(c & 127) << shift
      if (c < 128 || c === undefined) { break }
      shift += 7n
    }
    return big <= 9007199254740991n ? Number(big) : big
  }

  next() {
    if (this.p >= this.stop) { return false }
    const tag = this.varint()
    this.field = Math.floor(tag / 8)
    const wire = this.wire = tag % 8
    if (wire === 0) {
      this.num = this.varint()
    } else if (wire === 2) {
      const len = this.varint()
      this.at = this.p
      this.to = this.p + len
      if (this.to > this.stop) { throw new Error('the .pftrace is cut short') }
      this.p = this.to
    } else if (wire === 1) {
      this.num = new DataView(this.buf.buffer, this.buf.byteOffset + this.p, 8).getFloat64(0, true)
      this.at = this.p
      this.p += 8
    } else if (wire === 5) {
      this.num = new DataView(this.buf.buffer, this.buf.byteOffset + this.p, 4).getFloat32(0, true)
      this.p += 4
    } else {
      throw new Error('the .pftrace is damaged')
    }
    return true
  }

  str() { return text.decode(this.buf.subarray(this.at, this.to)) }
  sub() { return new Msg(this.buf, this.at, this.to) }
}

const signed = (v) => (typeof v === 'bigint' ? Number(BigInt.asIntN(64, v)) : v)

/** Text that grows; remembers where each piece went. */
class TextOut {
  constructor() {
    this.parts = []
    this.buf = new Uint8Array(1 << 20)
    this.n = 0
    this.done = 0
  }

  add(s) {
    if (this.buf.length - this.n < s.length * 3) {
      this.flush()
      if (s.length * 3 > this.buf.length) { this.buf = new Uint8Array(s.length * 3) }
    }
    const off = this.done + this.n
    const { written } = this.enc.encodeInto(s, this.buf.subarray(this.n))
    this.n += written
    return [off, written]
  }

  flush() {
    if (this.n) { this.parts.push(this.buf.slice(0, this.n)); this.done += this.n; this.n = 0 }
  }

  text() { this.flush(); return this.parts }
}
TextOut.prototype.enc = new TextEncoder()

/** @returns {Promise<Uint8Array[]>} the args text that argOff / argLen point into */
export async function parsePftrace(buf, b) {
  const r = new Reader(b)
  await r.packets(buf)
  r.finish()
  return r.out.text()
}

class Reader {
  constructor(b) {
    this.b = b
    this.out = new TextOut()
    this.tracks = new Map()
    this.seqs = new Map()
    this.origin = null // ns, BigInt or Number
    this.begins = []
    this.ends = []
    this.loose = []
    this.ahead = null // ns from trace time to the wall clock
    this.last = 0
  }

  async packets(buf) {
    const trace = new Msg(buf)
    while (trace.next()) {
      if (trace.field === 1) {
        const squeezed = this.packet(trace.sub())
        if (squeezed) {
          const s = new Blob([squeezed]).stream().pipeThrough(new DecompressionStream('deflate'))
          await this.packets(new Uint8Array(await new Response(s).arrayBuffer()))
        }
      }
    }
  }

  packet(m) {
    let ts = 0, seq = 0, flags = 0, clock = 0
    let body = 0, bodyField = 0, interned = null, other = 0
    while (m.next()) {
      switch (m.field) {
        case 8: ts = m.num; break
        case 10: seq = m.num; break
        case 13: flags = m.num; break
        case 58: clock = m.num; break
        case 12: interned = m.sub(); break
        case 59: clock = Math.max(clock, this.defaults(m.sub())); break
        case 50: return m.buf.subarray(m.at, m.to)
        case 5: case 6: case 11: case 52: case 53: case 60: bodyField = m.field; body = m.sub(); break
        default: if (m.wire === 2) { other = m.field }
      }
    }
    if (other && !bodyField && !interned) { this.b.saw(`"${other}" packets`) }
    if (clock >= 64) {
      throw new Error('this .pftrace was recorded by something other than the PyTorch profiler (it uses Perfetto SDK clocks)')
    }
    let st = this.seqs.get(seq)
    if (!st || flags & 1) {
      this.seqs.set(seq, st = { names: new Map(), cats: new Map(), argNames: new Map(), strings: new Map(), specs: new Map(), kernels: new Map(), kernelArgs: new Map(), counters: new Map() })
    }
    if (interned) { this.intern(interned, st) }
    if (bodyField === 5) { this.metadata(body) }
    if (bodyField === 6) { this.clocks(body) }
    if (bodyField === 60) { this.track(body) }
    if (bodyField === 11) { this.slice(body, this.us(ts), st) }
    if (bodyField === 53) { this.gpu(body, this.us(ts), st) }
    if (bodyField === 52) { this.gpuCounter(body, this.us(ts), st) }
    return null
  }

  /** Nanoseconds to microseconds after the origin, exactly. */
  us(ts) {
    if (this.origin === null) { this.origin = ts; this.b.origin = 0 }
    const us = (typeof ts === 'bigint' || typeof this.origin === 'bigint'
      ? Number(BigInt(ts) - BigInt(this.origin)) : ts - this.origin) / 1000
    this.last = Math.max(this.last, us)
    return us
  }

  defaults(m) {
    while (m.next()) { if (m.field === 58) { return m.num } }
    return 0
  }

  clocks(m) {
    const at = {}
    while (m.next()) {
      if (m.field !== 1) { continue }
      const c = m.sub()
      let id = 0, ts = 0
      while (c.next()) { if (c.field === 1) { id = c.num } else if (c.field === 2) { ts = c.num } }
      at[id] = ts
    }
    if (at[1] !== undefined && at[6] !== undefined) { this.ahead ??= BigInt(at[1]) - BigInt(at[6]) }
  }

  /** What the JSON export keeps at the top level: GPU names, rank, versions. */
  metadata(m) {
    while (m.next()) {
      if (m.field !== 2) { continue }
      const d = m.sub()
      let k = '', v = null
      while (d.next()) {
        if (d.field === 1) { k = d.str() } else if (d.field === 5) { try { v = JSON.parse(d.str()) } catch { v = d.str() } }
        else { v = d.field === 2 ? d.str() : d.num }
      }
      this.b.meta[k] = v
    }
  }

  track(m) {
    const t = { pid: 0, tid: 0, name: '', thread: false, gpu: false }
    let uuid = 0
    while (m.next()) {
      if (m.field === 1) { uuid = m.num } else if (m.field === 2) { t.name = m.str() } else if (m.field === 4 || m.field === 3) {
        const thread = m.field === 4
        const d = m.sub()
        t.thread = thread
        while (d.next()) {
          if (d.field === 1) { t.pid = signed(d.num) } else if (d.field === 2 && thread) { t.tid = signed(d.num) }
          else if (d.field === (thread ? 5 : 6)) { t.name = d.str() }
        }
      }
    }
    // The encoder keeps pids positive; the overhead lane's is really -1.
    if (t.pid === 0x7fffffff) { t.pid = -1 }
    if (!t.thread && !t.pid) { t.pid = String(uuid) }
    this.tracks.set(uuid, t)
  }

  intern(m, st) {
    while (m.next()) {
      const f = m.field
      if (f === 47) { this.internCounters(m.sub(), st); continue }
      const into = f === 1 ? st.cats : f === 2 ? st.names : f === 3 ? st.argNames : f === 29 ? st.strings
        : f === 24 ? st.specs : f === 1000 ? st.kernels : f === 1001 ? st.kernelArgs : null
      if (!into) { continue }
      const e = m.sub()
      let iid = 0, name = ''
      while (e.next()) {
        if (e.field === 1) { iid = e.num } else if (e.field === 2 || (f === 1000 && e.field === 3)) { name = e.str() }
      }
      into.set(iid, name)
    }
  }

  internCounters(m, st) {
    const d = { gpu: 0, specs: new Map() }
    let iid = 0
    while (m.next()) {
      if (m.field === 1) { iid = m.num } else if (m.field === 3) { d.gpu = m.num } else if (m.field === 2) {
        const c = m.sub()
        while (c.next()) {
          if (c.field !== 1) { continue }
          const s = c.sub()
          let id = 0, name = ''
          while (s.next()) { if (s.field === 1) { id = s.num } else if (s.field === 2) { name = s.str() } }
          d.specs.set(id, name)
        }
      }
    }
    st.counters.set(iid, d)
  }

  slice(m, ts, st) {
    let type = 0, uuid = 0, name = '', cat = '', value = null
    let args = null
    while (m.next()) {
      switch (m.field) {
        case 9: type = m.num; break
        case 11: uuid = m.num; break
        case 10: name = st.names.get(m.num) ?? ''; break
        case 23: name = m.str(); break
        case 3: cat = st.cats.get(m.num) ?? ''; break
        case 22: cat = m.str(); break
        case 30: value = signed(m.num); break
        case 44: value = m.num; break
        case 4: args ??= {}; this.arg(m.sub(), st, args); break
      }
    }
    if (type === 1) {
      if (this.ends.length) { this.settle() }
      this.begins.push({ ts, uuid, name, cat, args })
    } else if (type === 2) {
      this.ends.push({ ts, uuid })
    } else if (type === 3) {
      this.b.saw('moments')
      this.b.marks.push({ name, ts, dur: 0 })
    } else if (type === 4 && value !== null) {
      this.b.saw('counter samples')
      this.b.counter(this.tracks.get(uuid)?.name || 'counter', '', ts, value)
    }
  }

  /**
   * Match up the BEGINs and ENDs read since the last time.
   *
   * cuspy writes a whole group's BEGINs and then its ENDs, in the same order,
   * so the k-th of one belongs to the k-th of the other. That beats pairing
   * them up by time, which goes wrong where one slice ends exactly as the next
   * begins. Packets in time order are from something else, and are left to
   * be paired the usual way, with a stack per track.
   */
  settle() {
    const { begins, ends } = this
    this.begins = []
    this.ends = []
    let grouped = begins.length === ends.length && begins.every((s, i) => s.uuid === ends[i].uuid && ends[i].ts >= s.ts)
    if (grouped) {
      const all = [...begins, ...ends]
      grouped = all.some((s, i) => i > 0 && s.ts < all[i - 1].ts)
    }
    if (grouped) { begins.forEach((s, i) => this.emit(s, ends[i].ts)) } else {
      for (const s of begins) { this.loose.push(s) }
      for (const s of ends) { this.loose.push(s) }
    }
  }

  finish() {
    this.settle()
    const open = new Map()
    for (const s of this.loose.sort((a, b) => a.ts - b.ts)) {
      if (!open.has(s.uuid)) { open.set(s.uuid, []) }
      const stack = open.get(s.uuid)
      if (s.name !== undefined) { stack.push(s) } else if (stack.length) { this.emit(stack.pop(), s.ts) }
    }
    const unfinished = [...open.values()].flat()
    for (const s of unfinished) { this.emit(s, this.last) }
    if (unfinished.length) { this.b.warnings.push(`${unfinished.length} events never ended in the recording. They are drawn up to its end.`) }
    if (this.ahead !== null && this.origin !== null) {
      const epoch = Number((this.ahead + BigInt(this.origin)) / 1000n)
      if (epoch > 1e15) { this.b.epochUs = epoch }
    }
  }

  emit(s, end) {
    const { b } = this
    const t = this.tracks.get(s.uuid) ?? { pid: 0, tid: String(s.uuid), name: '' }
    let kind = kindOf(s.cat)
    // Two kinds are written without a category.
    if (!s.cat && s.args && 'cuda_sync_kind' in s.args) { kind = K.sync } else if (!s.cat && t.pid === -1) { kind = K.overhead }
    const thread = b.thread(t.pid, t.tid)
    if (t.name && !b.threads[thread].name) { b.threads[thread].name = t.name }
    this.push(thread, kind, s.name, s.ts, end - s.ts, s.args)
  }

  push(thread, kind, name, ts, dur, args) {
    let ref = 0, off = 0, len = 0
    if (args) {
      ref = args.correlation !== undefined ? Number(args.correlation) >>> 0
        : packSeq(args['Sequence number'] ?? -1, args['Fwd thread id'] > 0);
      [off, len] = this.out.add(JSON.stringify(args))
    }
    if (RANGES.has(kind)) { ref = args?.['External id'] ?? 0 }
    this.b.saw(KIND_LABEL[kind])
    this.b.push(thread, kind, this.b.name(name), ts, dur, ref, off, len)
  }

  arg(m, st, into) {
    let name = '', v = null, dict = null, list = null
    while (m.next()) {
      switch (m.field) {
        case 1: name = st.argNames.get(m.num) ?? ''; break
        case 10: name = m.str(); break
        case 2: v = !!m.num; break
        case 3: case 4: case 7: v = signed(m.num); break
        case 5: v = m.num; break
        case 6: case 9: v = m.str(); break
        case 17: v = st.strings.get(m.num) ?? ''; break
        case 11: dict ??= {}; this.arg(m.sub(), st, dict); break
        case 12: list ??= []; list.push(Object.values(this.arg(m.sub(), st, {}))[0]); break
      }
    }
    into[name] = dict ?? list ?? v ?? []
    return into
  }

  gpu(m, ts, st) {
    const args = {}
    const after = []
    let dur = 0, gpu = 0, id = 0, queue = '', stage = '', name = '', kernel = ''
    while (m.next()) {
      switch (m.field) {
        case 1: id = m.num; break
        case 2: dur = m.num / 1000; break
        case 11: gpu = m.num; break
        case 13: queue = st.specs.get(m.num) ?? String(m.num); break
        case 14: stage = st.specs.get(m.num) ?? ''; break
        case 17: name = m.str(); break
        case 18: after.push(m.num); break
        case 20: name = st.names.get(m.num) ?? ''; break
        case 19: kernel = st.kernels.get(m.num) ?? ''; break
        case 21: this.launch(m.sub(), st, args); break
        case 6: {
          const e = m.sub()
          let k = '', v = ''
          while (e.next()) { if (e.field === 1) { k = e.str() } else if (e.field === 2) { v = e.str() } }
          args[k] = /^-?\d{1,15}$/.test(v) ? Number(v) : v
          break
        }
      }
    }
    const kind = { Kernel: K.kernel, Memcpy: K.memcpy, Memset: K.memset, Annotation: K.gpuAnnotation }[stage] ?? K.graphNode
    // Lanes are named "[07] stream 7", or "[07] DP" when something named them.
    const lane = /^\[(\d+)\]/.exec(queue)
    const thread = this.b.thread(gpu, lane ? Number(lane[1]) : queue)
    this.b.threads[thread].name ||= queue
    this.push(thread, kind, name || kernel || stage, ts, dur, args)
    if ('graph id' in args) { this.b.wait('from', id, thread, ts + dur) }
    for (const x of after) { this.b.wait('to', x, thread, ts) }
  }

  launch(m, st, args) {
    while (m.next()) {
      const d = m.sub()
      if (m.field === 1 || m.field === 2) {
        const v = [0, 0, 0]
        while (d.next()) { v[d.field - 1] = d.num }
        args[m.field === 1 ? 'grid' : 'block'] = v
      } else if (m.field === 3) {
        let k = '', v = 0
        while (d.next()) {
          if (d.field === 1) { k = st.kernelArgs.get(d.num) ?? '' } else if (d.field === 2) { k = d.str() }
          else { v = d.field === 6 ? d.str() : signed(d.num) }
        }
        args[k.replaceAll('_', ' ')] = v
      }
    }
  }

  gpuCounter(m, ts, st) {
    let desc = null
    const samples = []
    while (m.next()) {
      if (m.field === 4) { desc = st.counters.get(m.num) } else if (m.field === 2) {
        const c = m.sub()
        const s = { id: 0, v: 0 }
        while (c.next()) { if (c.field === 1) { s.id = c.num } else { s.v = signed(c.num) } }
        samples.push(s)
      }
    }
    this.b.saw('counter samples', samples.length)
    for (const s of samples) { this.b.counter(`GPU ${desc?.gpu ?? 0} ${desc?.specs.get(s.id) ?? `counter ${s.id}`}`, '', ts, s.v) }
  }
}
