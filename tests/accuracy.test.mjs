// Is it right? Everything here is checked against somebody else's answer:
// PyTorch's key_averages(), the links Kineto wrote in the file, or a plain
// JSON.parse of it. (scripts/verify.py does the same with Perfetto's engine.)

import assert from 'node:assert/strict'
import { openAsBlob, readFileSync } from 'node:fs'
import { test } from 'node:test'
import { gunzipSync } from 'node:zlib'

import { K } from '../src/lib/kinds.js'
import { coverage } from '../src/lib/coverage.js'
import { loadTrace } from '../src/lib/load.js'
import { TABLES, argsOf, cpuStats, kernelStats, launchOf, outOfMemory, parents, partnerOf, ranAfter, ranBefore, short, waitedFor } from '../src/lib/model.js'
import { bytes } from '../src/lib/format.js'

const file = (f) => new URL(`../${f}`, import.meta.url)
const FILES = ['public/samples/kineto.json.gz', 'public/samples/starved.json.gz', 'public/samples/ddp-rank0.json.gz', 'tests/fixtures/cuspy.json.gz', 'tests/fixtures/graphs.json.gz', 'public/samples/features.json.gz', 'public/samples/compiled.json.gz', 'public/samples/sync.json.gz']
const open = async (f) => ({ m: await loadTrace(await openAsBlob(file(f))), raw: JSON.parse(gunzipSync(readFileSync(file(f)))) })
const close = (a, b, what) => assert.ok(Math.abs(a - b) <= 0.5, `${what}: ${a}, PyTorch says ${b}`) // µs, summed over calls

test('the tables are PyTorch\'s key_averages()', async () => {
  const { m } = await open('public/samples/kineto.json.gz')
  const ref = new Map()
  for (const r of JSON.parse(readFileSync(file('tests/fixtures/kineto.averages.json')))) {
    // A range has a row for each side; the CPU's is the one with CPU time.
    if (!ref.has(r.key) || r.cpu_time_total) { ref.set(r.key, r) }
  }
  let n = 0
  for (const r of [...cpuStats(m, TABLES.ops), ...cpuStats(m, TABLES.ranges)]) {
    const name = m.names[r.id]
    if (name.startsWith('ProfilerStep')) { continue } // PyTorch adds the steps together
    const q = ref.get(name)
    assert.equal(r.count, q.count, name)
    close(r.total, q.cpu_time_total, name)
    if (!q.is_user_annotation) { close(r.self, q.self_cpu_time_total, `${name}, self`) }
    // aten::arange calls itself, and PyTorch counts what is under it at both levels.
    const twice = name === 'aten::arange' ? 2 : 1
    close(r.gpu * twice, q.device_time_total, `${name}, GPU`)
    // PyTorch gives a range the memory of every thread that ran meanwhile, but
    // the GPU time of its own thread only. Here both are its own thread's.
    if (!q.is_user_annotation) {
      assert.equal(r.mem * twice, q.device_memory_usage, name)
      assert.equal(r.cpuMem, q.cpu_memory_usage, name)
    }
    n++
  }
  for (const r of kernelStats(m)) {
    const q = ref.get(m.names[r.id])
    assert.equal(r.count, q.count)
    close(r.total, q.self_device_time_total, m.names[r.id])
    n++
  }
  assert.ok(n > 150, `${n} rows compared`)
})

for (const f of ['cuspy', 'graphs']) test(`every event in ${f}.pftrace is shown somewhere`, async () => {
  const m = await loadTrace(await openAsBlob(file(`public/samples/${f}.pftrace.gz`)))
  const c = coverage(m)
  assert.deepEqual(c.filter((r) => !r.where), [])
  assert.equal(c.reduce((n, r) => n + r.n, 0), m.n + m.marks.length + m.counters.reduce((n, x) => n + x.ts.length, 0))
})

for (const f of FILES) {
  test(`${f}: every record is shown somewhere`, async () => {
    const { m, raw } = await open(f)
    const c = coverage(m)
    assert.equal(c.reduce((s, r) => s + r.n, 0), raw.traceEvents.length)
    assert.deepEqual(c.filter((r) => !r.where), [])
    for (const k of Object.keys(raw)) { if (k !== 'traceEvents') { assert.deepEqual(m.meta[k], raw[k], k) } }
  })

  test(`${f}: links go where the profiler drew them`, async () => {
    const { m, raw } = await open(f)
    const X = raw.traceEvents.filter((e) => e.ph === 'X' && e.cat !== 'Trace')
    const t0 = Math.min(...raw.traceEvents.filter((e) => (e.ph === 'X' && e.cat !== 'Trace') || e.cat === 'cpu_instant_event').map((e) => e.ts))
    // Our event for a raw one: same name, start and length to the nanosecond or so.
    const at = new Map()
    for (let i = 0; i < m.n; i++) {
      const k = m.names[m.name[i]]
      if (!at.has(k)) { at.set(k, []) }
      at.get(k).push(i)
    }
    const ours = (e) => at.get(e.name).find((i) => Math.abs(m.ts[i] - (e.ts - t0)) < 0.0025 && Math.abs(m.dur[i] - e.dur) < 0.0015)
    const startsAt = new Map()
    for (const e of X) {
      const k = `${e.pid}/${e.tid}/${e.ts}`
      if (!startsAt.has(k)) { startsAt.set(k, []) }
      startsAt.get(k).push(e)
    }
    const flows = new Map()
    for (const e of raw.traceEvents) {
      if ((e.cat !== 'ac2g' && e.cat !== 'fwdbwd') || e.id >= 2 ** 40) { continue } // the rest join graph nodes, below
      const k = `${e.cat}/${e.id}`
      if (!flows.has(k)) { flows.set(k, { cat: e.cat, s: [], f: [] }) }
      flows.get(k)[e.ph].push(startsAt.get(`${e.pid}/${e.tid}/${e.ts}`) ?? [])
    }
    const wrong = []
    let n = 0
    for (const { cat, s, f: ends } of flows.values()) {
      for (const end of ends) {
        // Calls that started no work end a flow nobody began.
        if (!s.length || end.every((e) => /^cuda_(runtime|driver)$/.test(e.cat))) { continue }
        n++
        const from = new Set(s[0].map(ours))
        const link = cat === 'ac2g' ? launchOf : partnerOf
        if (!end.map(ours).some((i) => i !== undefined && from.has(link(m, i)))) { wrong.push([cat, end.map((e) => e.name), s[0].map((e) => e.name)]) }
      }
    }
    assert.ok(n > (f.includes('graphs') ? 70 : f.includes('features') ? 60 : 200), `only ${n} links`) // graphs: one launch starts a whole graph; features: a short trace
    assert.deepEqual(wrong.slice(0, 5), [], `${wrong.length} of ${n}`)
  })
}

test('kernels launched from a thread cuspy lost are put under the ops Kineto says launch them', async () => {
  // The same model recorded by both. Kineto numbers the op behind each kernel;
  // cuspy does not, and the viewer works it out (Builder.adoptOrphans).
  const { raw } = await open('public/samples/kineto.json.gz')
  const op = new Map()
  for (const e of raw.traceEvents) { if (e.cat === 'cpu_op') { op.set(e.args['External id'], e.name) } }
  const kineto = raw.traceEvents.filter((e) => e.cat === 'kernel').map((e) => `${op.get(e.args['External id'])} -> ${e.name}`)

  const { m } = await open('tests/fixtures/cuspy.json.gz')
  const cuspy = []
  for (let i = 0; i < m.n; i++) {
    if (m.kind[i] !== K.kernel) { continue }
    const from = parents(m, launchOf(m, i)).filter((p) => m.kind[p] === K.op).at(-1)
    cuspy.push(`${m.names[m.name[from]]} -> ${m.names[m.name[i]]}`)
  }
  assert.equal(cuspy.length, 540)
  assert.deepEqual(cuspy.sort(), kineto.sort())
})

test('the order of a CUDA graph is the one in both of cuspy\'s files', async () => {
  // The .pftrace lists the events each one waits for; the JSON draws arrows
  // between points in time. Both were written from the graph itself.
  const edges = async (f) => {
    const m = await loadTrace(await openAsBlob(file(f)))
    const node = async (i) => { const a = await argsOf(m, i); return `${a.correlation}/${a['graph node id'] ?? 0}` /* the .pftrace leaves out a 0 */ }
    const out = []
    for (let i = 0; i < m.n; i++) {
      for (const j of ranAfter(m, i)) {
        assert.ok(ranBefore(m, j).includes(i))
        out.push(`${await node(j)} -> ${await node(i)}`)
      }
    }
    return out.sort()
  }
  const a = await edges('public/samples/graphs.pftrace.gz')
  assert.deepEqual(a, await edges('tests/fixtures/graphs.json.gz'))
  const { raw } = await open('tests/fixtures/graphs.json.gz')
  assert.equal(a.length, raw.traceEvents.filter((e) => e.ph === 'f' && e.id >= 2 ** 40).length)
})

test('a CUDA graph is launched by the op that runs it', async () => {
  // As Kineto has it for the same program: the backward one on autograd's thread,
  // which cuspy lost, among calls made between ops.
  const m = await loadTrace(await openAsBlob(file('public/samples/graphs.pftrace.gz')))
  const by = []
  for (let i = 0; i < m.n; i++) {
    if (m.names[m.name[i]] === 'cudaGraphLaunch') { by.push(m.names[m.name[parents(m, i).filter((p) => m.kind[p] === K.op).at(-1)]]) }
  }
  assert.deepEqual(by.sort(), ['Graphed', 'Graphed', 'Graphed', 'GraphedBackward', 'GraphedBackward', 'GraphedBackward'])
})

test('a wait on a CUDA event leads to the call that recorded it, and to the work before that', async () => {
  const { m, raw } = await open('public/samples/features.json.gz')
  const calls = new Map(raw.traceEvents.filter((e) => /^cuda_(runtime|driver)$/.test(e.cat)).map((e) => [e.args.correlation, e]))
  let n = 0, found = 0
  for (let i = 0; i < m.n; i++) {
    if (m.kind[i] !== K.sync) { continue }
    const args = await argsOf(m, i)
    const w = waitedFor(m, i, args)
    if (!w) { continue }
    n++
    const want = calls.get(args.wait_on_cuda_event_record_corr_id)
    if (!want) { assert.equal(w.record, -1); continue }
    assert.equal(m.names[m.name[w.record]], want.name)
    assert.match(want.name, /^cudaEventRecord/)
    assert.equal((await argsOf(m, w.record)).correlation, want.args.correlation)
    // A wait cannot end before what it waited for, and the work is on the stream the profiler names.
    assert.ok(w.work >= 0)
    assert.ok(m.ts[w.work] + m.dur[w.work] <= m.ts[i] + m.dur[i] + 0.001)
    assert.equal((await argsOf(m, w.work)).stream, args.wait_on_stream)
    found++
  }
  assert.ok(n >= 10 && found >= n - 2, `${found} of ${n}`)
})

test('a failed allocation says so', async () => {
  const { m, raw } = await open('public/samples/features.json.gz')
  const want = raw.traceEvents.filter((e) => e.name === '[OutOfMemory]')
  assert.ok(want.length > 0)
  assert.deepEqual(outOfMemory(m).map((i) => short(m, i)), want.map((e) => `out of memory: ${bytes(e.args.Bytes)} asked for`))
  assert.equal(bytes(2 ** 45), '32.0 TiB')
})
