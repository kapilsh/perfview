import assert from 'node:assert/strict'
import { openAsBlob } from 'node:fs'
import { test } from 'node:test'
import zlib from 'node:zlib'

import { G, K } from '../src/lib/kinds.js'
import { loadTrace, readPart } from '../src/lib/load.js'
import { TABLES, argsOf, busyIn, cpuStats, devices, idleGaps, kernelStats, launchOf, parents, short, steps } from '../src/lib/model.js'

const { gzipSync, zstdCompressSync } = zlib // zstd came to Node in 22.15
const open = async (f) => loadTrace(await openAsBlob(new URL(`../${f}`, import.meta.url)))
const json = (o) => loadTrace(new Blob([typeof o === 'string' ? o : JSON.stringify(o)]))
const X = (cat, name, ts, dur, args = {}, pid = 1, tid = 1) => ({ ph: 'X', cat, name, pid, tid, ts, dur, args })

/** Lanes by what they are, since the two formats number threads differently. */
function lanes(m) {
  const out = new Map()
  for (const t of m.tracks) {
    for (let l = 0; l < t.lanes; l++) { out.set(`${m.threads[t.thread].label} ${t.group} ${l}`, [m.laneStart[t.lane + l], m.laneStart[t.lane + l + 1]]) }
  }
  return out
}

test('cuspy: the .pftrace and JSON of one capture read the same', async () => {
  const a = await open('public/samples/cuspy.pftrace.gz'), b = await open('tests/fixtures/cuspy.json.gz')
  assert.equal(a.format, 'pftrace')
  assert.equal(a.n, b.n)
  const count = (m) => Array.from({ length: 14 }, (_, k) => m.kind.reduce((n, x) => n + (x === k), 0))
  assert.deepEqual(count(a), count(b))
  const la = lanes(a), lb = lanes(b)
  assert.deepEqual([...la.keys()].sort(), [...lb.keys()].sort())
  // The JSON's microseconds went through a double, so allow them a nanosecond.
  const near = (x, y) => Math.abs(x - y) < 0.0015
  for (const [key, [lo, hi]] of la) {
    const [p, q] = lb.get(key)
    assert.equal(hi - lo, q - p, key)
    for (let i = 0; i < hi - lo; i++) {
      const what = `${key}: ${a.names[a.name[lo + i]]} at ${a.ts[lo + i]} for ${a.dur[lo + i]}, ${b.names[b.name[p + i]]} at ${b.ts[p + i]} for ${b.dur[p + i]}`
      assert.equal(a.names[a.name[lo + i]], b.names[b.name[p + i]], what)
      assert.ok(near(a.ts[lo + i], b.ts[p + i]) && near(a.dur[lo + i], b.dur[p + i]), what)
    }
  }
  assert.ok(Math.abs(a.wallStart - b.wallStart) < 1)
  assert.equal(a.meta.deviceProperties[0].name, b.meta.deviceProperties[0].name)
})

for (const f of ['public/samples/cuspy.pftrace.gz', 'tests/fixtures/cuspy.json.gz', 'public/samples/kineto.json.gz']) {
  test(`${f}: every kernel leads back to the op that launched it`, async () => {
    const m = await open(f)
    let n = 0
    for (const t of m.tracks) {
      if (t.group !== G.gpu) { continue }
      for (let i = t.lo; i < t.hi; i++) {
        const l = launchOf(m, i)
        assert.ok(l >= 0, short(m, i))
        assert.ok(parents(m, l).length > 0, `${short(m, i)} was launched from no op`)
        assert.ok(m.ts[i] >= m.ts[l])
        n++
      }
    }
    assert.ok(n > 500)
    assert.equal(steps(m).length, 3)
  })
}

test('a starved GPU is put down to the sleep that starved it', async () => {
  const m = await open('public/samples/starved.json.gz')
  const [d] = devices(m)
  assert.ok(busyIn(d, 0, m.span) / m.span < 0.4)
  const [g] = idleGaps(m, d)
  assert.ok(g.end - g.start > 25000)
  assert.match(short(m, g.cause), /sleep/)
})

test('a time printed from a double is read as that double, to the nanosecond', async () => {
  // From cuspy's JSON of a warpdrive megakernel capture: its .pftrace has the
  // second at 84,212,665 ns. The digits say 665.5; the double they spell, 665.49.
  const m = await json(`{"traceEvents": [
    {"ph": "X", "cat": "cpu_op", "name": "a", "pid": 1, "tid": 1, "ts": 5651080913468.064, "dur": 1},
    {"ph": "X", "cat": "cpu_op", "name": "b", "pid": 1, "tid": 1, "ts": 5651080997680.7295, "dur": 1},
    {"ph": "X", "cat": "cpu_op", "name": "c", "pid": 1, "tid": 1, "ts": 5651080997690.5, "dur": 1}]}`)
  const ns = (i) => (m.ts[i] - m.ts[0]) * 1000
  assert.ok(Math.abs(ns(1) - 84212665) < 1e-3, `${ns(1)}`)
  assert.ok(Math.abs(ns(2) - 84222436) < 1e-3, `${ns(2)}`) // fewer decimals are read as written
})

test('kernels that overlap the next on their stream take two lanes, not a lane each', async () => {
  // Programmatic dependent launch: each starts before the last ends, as a warpdrive
  // megakernel's 29 launches of a decode step do.
  const m = await json({ traceEvents: Array.from({ length: 29 }, (_, n) => X('kernel', `layer ${n}`, 100 + 125 * n, 139, { correlation: n + 1 }, 0, 7)) })
  const [t] = m.tracks.filter((x) => x.group === G.gpu)
  assert.equal(t.lanes, 2)
  for (let l = t.lane; l < t.lane + t.lanes; l++) {
    for (let i = m.laneStart[l] + 1; i < m.laneStart[l + 1]; i++) { assert.ok(m.ts[i] >= m.ts[i - 1] + m.dur[i - 1]) }
  }
  assert.equal(busyIn(devices(m)[0], 0, m.span), 125 * 28 + 139)
})

test('nesting, self time and GPU time', async () => {
  const m = await json({ traceEvents: [
    X('cuda_runtime', 'cudaLaunchKernel', 30, 5, { correlation: 7 }),
    X('cpu_op', 'outer', 10, 50), X('cpu_op', 'inner', 20, 20),
    X('kernel', 'k', 100, 40, { correlation: 7 }, 0, 7),
  ] })
  const ops = Object.fromEntries(cpuStats(m, TABLES.ops).map((r) => [m.names[r.id], r]))
  assert.equal(ops.outer.self, 30)
  assert.equal(ops.inner.self, 15)
  assert.equal(ops.outer.gpu, 40)
  assert.equal(kernelStats(m)[0].total, 40)
  assert.equal(m.span, 130)
})

test('events split across pieces, escapes, and args with brackets in them', async () => {
  const big = Array.from({ length: 60000 }, (_, i) => X('cpu_op', `op "${i % 50}" \\ }]`, i * 10, 5, { note: 'a } ] " b', dims: [[1, 2], []] }))
  const text = JSON.stringify({ deviceProperties: [{ id: 0 }], traceEvents: big, traceName: 'x' }, null, 2)
  assert.ok(text.length > 16 << 20)
  const m = await json(text)
  assert.equal(m.n, 60000)
  assert.ok(m.names.includes('op "49" \\ }]'))
  assert.equal(m.meta.traceName, 'x')
  assert.deepEqual(await argsOf(m, 59999), { note: 'a } ] " b', dims: [[1, 2], []] })
})

test('epoch timestamps keep their nanoseconds', async () => {
  const m = await json('{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"a","pid":1,"tid":1,"ts":1714879631846271.125,"dur":1},{"ph":"X","cat":"cpu_op","name":"b","pid":1,"tid":1,"ts":1714879631846273.250,"dur":1}]}')
  assert.equal(m.ts[1] - m.ts[0], 2.125)
})

test('a bare event array, a truncated file, and things that are not traces', async () => {
  assert.equal((await json([X('cpu_op', 'a', 1, 1)])).n, 1)
  const cut = await json(JSON.stringify({ traceEvents: [X('cpu_op', 'a', 1, 1), X('cpu_op', 'b', 3, 1)] }).slice(0, -30))
  assert.equal(cut.n, 1)
  assert.match(cut.warnings[0], /cut short/)
  await assert.rejects(json('{"hello": 1}'), /not a profiler trace/)
  await assert.rejects(json('hello'), /not a PyTorch profiler trace/)
  await assert.rejects(json(''), /empty/)
})

test('driver calls stranded on a phantom thread go home', async () => {
  const m = await json({ traceEvents: [
    X('cpu_op', 'aten::mm', 0, 100, {}, 5, 6), X('cpu_op', 'other', 500, 10, {}, 5, 5),
    X('cuda_driver', 'cuLaunchKernel', 40, 5, { correlation: 3 }, 5, 999),
  ] })
  const i = m.kind.indexOf(K.driver)
  assert.equal(m.names[m.name[parents(m, i)[0]]], 'aten::mm')
})

test('zstd and gzip files, whatever they are called', async () => {
  const text = JSON.stringify({ traceEvents: [X('cpu_op', 'a', 1, 1)] })
  assert.equal((await loadTrace(new Blob([gzipSync(text)]))).n, 1)
  if (zstdCompressSync) { assert.equal((await loadTrace(new Blob([zstdCompressSync(text)]))).n, 1) }
})

test('read in parts, a file comes out exactly as it does whole', async () => {
  const text = JSON.stringify({ traceEvents: Array.from({ length: 30000 }, (_, i) => X('cpu_op', `op ${i % 900}`, 1714879631846271 + i * 10.125, 5.25, { 'Sequence number': i }, 1, i % 3)), traceName: 'x' })
  const load = async (blob, readers) => {
    let reads = 0
    const m = await loadTrace(blob, { readers, read: (...a) => { reads++; return readPart(...a) } })
    return { m, reads }
  }
  const same = (a, b) => { for (const k of Object.keys(a)) { if (k !== 'args') { assert.deepEqual(a[k], b[k], k) } } }
  const whole = await load(new Blob([text]), 1)
  const parts = await load(new Blob([text]), 5)
  assert.equal(parts.reads, 5) // a sixth would mean it gave up and started again
  same(whole.m, parts.m)
  assert.deepEqual(await argsOf(parts.m, 20000), await argsOf(whole.m, 20000))

  // Args that look like events: every cut lands inside one, and it has to notice.
  const trick = JSON.stringify({ traceEvents: Array.from({ length: 4 }, (_, i) => X('cpu_op', 'a', i * 10, 5, { list: Array.from({ length: 4000 }, () => ({ name: 'not an event', ph: 'X', ts: 1 })) })) })
  const fooled = await load(new Blob([trick]), 3)
  assert.equal(fooled.reads, 4)
  assert.equal(fooled.m.n, 4)
  same((await load(new Blob([trick]), 1)).m, fooled.m)
})
