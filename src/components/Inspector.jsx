import { useEffect, useMemo, useState } from 'react'

import { LEVELS, paint, paintOf } from '../lib/colors.js'
import { bytes, count, pct, time } from '../lib/format.js'
import { G, K, KIND_LABEL } from '../lib/kinds.js'
import { TABLES, argsOf, busyIn, context, cpuStats, devices, kernelStats, launchOf, partnerOf, ranAfter, ranBefore, short, shortId, trackOf, waitedFor, workOf } from '../lib/model.js'
import { useStore } from '../store.js'

const STACK = [G.annotation, G.module, G.op, G.python]

/** What is selected: one event, or a stretch of time. Nothing, when nothing is. */
export default function Inspector({ m }) {
  const selected = useStore((s) => s.selected)
  const range = useStore((s) => s.range)
  const { clear } = useStore.getState()
  if (selected === null && !range) { return null }
  return (
    <aside className="insp" aria-label="Selection">
      <button className="x" onClick={clear} aria-label="Close" title="Close (Esc)">×</button>
      {selected !== null ? <Event key={selected} m={m} i={selected} /> : <Range m={m} range={range} />}
    </aside>
  )
}

function Link({ m, e }) {
  const theme = useStore((s) => s.theme)
  return (
    <button className="ev" onClick={() => useStore.getState().reveal(e, 'keep')} title={m.names[m.name[e]]}>
      <i style={{ background: paint[theme][paintOf(m)(e)][LEVELS] }} />
      <span>{short(m, e)}</span><em className="num">{time(m.dur[e])}</em>
    </button>
  )
}

function Event({ m, i }) {
  const theme = useStore((s) => s.theme)
  const [args, setArgs] = useState(null)
  useEffect(() => {
    let live = true
    argsOf(m, i).then((x) => { if (live) { setArgs(x) } })
    return () => { live = false }
  }, [m, i])

  const gpu = m.threads[trackOf(m, i).thread].gpu
  const launch = gpu ? launchOf(m, i) : -1
  const stack = useMemo(() => {
    const from = gpu ? launch : i
    return from < 0 ? [] : [...context(m, from, STACK), ...(gpu ? [from] : [])].reverse()
  }, [m, i, gpu, launch])
  const python = stack.filter((e) => m.kind[e] === K.python)
  const rest = stack.filter((e) => m.kind[e] !== K.python)
  const work = useMemo(() => (gpu ? [] : workOf(m, i)), [m, i, gpu])
  const partner = partnerOf(m, i)
  const waits = useMemo(() => waitedFor(m, i, args), [m, i, args])
  const full = m.names[m.name[i]]

  return (
    <>
      <section>
        <div className="kind"><i style={{ background: paint[theme][paintOf(m)(i)][LEVELS] }} />{KIND_LABEL[m.kind[i]]}</div>
        <h2>{short(m, i)}</h2>
        <dl className="num">
          <dt>Duration</dt><dd>{time(m.dur[i])}</dd>
          {!gpu && m.self[i] < m.dur[i] * 0.999 && <><dt>Self</dt><dd>{time(m.self[i])}</dd></>}
          <dt>Starts at</dt><dd>{time(m.ts[i])}</dd>
          {launch >= 0 && <><dt>Queued for</dt><dd title="From the launch call starting to the GPU starting on it">{time(m.ts[i] - m.ts[launch])}</dd></>}
        </dl>
        {full !== short(m, i) && <code className="full">{full}</code>}
      </section>
      {stack.length > 0 && (
        <section>
          <h3>{gpu ? 'Launched by' : 'Called from'}</h3>
          {rest.map((e) => <Link key={e} m={m} e={e} />)}
          {python.length > 0 && (
            <details><summary>Python stack, {python.length} frames</summary>{python.map((e) => <Link key={e} m={m} e={e} />)}</details>
          )}
        </section>
      )}
      {gpu && [['Runs after', ranAfter(m, i)], ['Runs before', ranBefore(m, i)]].map(([title, list]) => list.length > 0 && (
        <section key={title}>
          <h3 title="In its CUDA graph">{title}</h3>
          {list.slice(0, 20).map((e) => <Link key={e} m={m} e={e} />)}
        </section>
      ))}
      {waits && (
        <section>
          <h3 title="A CUDA event is reached when the work queued on its stream before it is done">Waits for</h3>
          {waits.work >= 0 && <><p className="muted">stream {waits.stream} to finish</p><Link m={m} e={waits.work} /></>}
          {waits.record >= 0
            ? <><p className="muted">{waits.work >= 0 ? 'as marked by' : 'an event recorded by'}</p><Link m={m} e={waits.record} /></>
            : <p className="muted">an event recorded before the trace began</p>}
        </section>
      )}
      {(work.length > 0 || partner >= 0) && (
        <section>
          {partner >= 0 && <><h3>{m.ref[i] & 1 ? 'Forward op' : 'Backward op'}</h3><Link m={m} e={partner} /></>}
          {work.length > 0 && <h3>GPU work started: {count(work.length)}, {time(work.reduce((s, e) => s + m.dur[e], 0))}</h3>}
          {work.slice().sort((a, b) => m.dur[b] - m.dur[a]).slice(0, 20).map((e) => <Link key={e} m={m} e={e} />)}
        </section>
      )}
      {args && Object.keys(args).length > 0 && (
        <section>
          <h3>Recorded with it</h3>
          <dl className="args">{Object.entries(args).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{show(k, v)}</dd></div>)}</dl>
        </section>
      )}
    </>
  )
}

function show(k, v) {
  if (k === 'bytes' && typeof v === 'number') { return `${bytes(v)} (${count(v)})` }
  return typeof v === 'object' ? JSON.stringify(v) : String(v)
}

function Range({ m, range }) {
  const [a, b] = range
  const kernels = useMemo(() => kernelStats(m, a, b), [m, a, b])
  const ops = useMemo(() => cpuStats(m, TABLES.ops, a, b).sort((x, y) => y.self - x.self), [m, a, b])
  return (
    <>
      <section>
        <div className="kind">Selected time</div>
        <h2 className="num">{time(b - a)}</h2>
        <dl className="num">
          {devices(m).map((d) => <div key={d.id} className="pair"><dt>GPU {d.id} busy</dt><dd>{pct(busyIn(d, a, b) / (b - a))}</dd></div>)}
        </dl>
        <p><button className="btn mini" onClick={() => useStore.getState().setView(a, b)}>Zoom to it (f)</button></p>
      </section>
      <Top m={m} title="GPU time" rows={kernels} by="total" />
      <Top m={m} title="CPU time, self" rows={ops} by="self" />
    </>
  )
}

function Top({ m, title, rows, by }) {
  return rows.length > 0 && (
    <section>
      <h3>{title}</h3>
      {rows.slice(0, 20).map((r) => (
        <button key={r.id} className="ev" onClick={() => useStore.getState().reveal(r.longest, 'see')} title={m.names[r.id]}>
          <span>{shortId(m, r.id)}</span><em className="num">{count(r.count)}× {time(r[by])}</em>
        </button>
      ))}
    </section>
  )
}
