import { useMemo, useState } from 'react'

import { bytes, count, pct, time } from '../lib/format.js'
import { TABLES, cpuStats, kernelStats, shortId } from '../lib/model.js'
import { useStore } from '../store.js'

const MAX = 400
const TABLE_LABEL = { ops: 'Ops', calls: 'CUDA calls', ranges: 'Ranges', modules: 'Modules', python: 'Python' }

function Th({ k, sorted, onSort, title, children }) {
  return (
    <th className="r" aria-sort={sorted === k ? 'descending' : undefined}>
      <button className={sorted === k ? 'on' : ''} title={title} onClick={() => onSort(k)}>{children}</button>
    </th>
  )
}

/** GPU kernels or CPU ops by name, on their own or against another trace. */
export default function Stats({ entry, of, onTimeline }) {
  const traces = useStore((s) => s.traces)
  const range = useStore((s) => s.range)
  const { reveal, setRange } = useStore.getState()
  const [filter, setFilter] = useState('')
  const [sort, setSort] = useState('total')
  const [against, setAgainst] = useState('')
  const m = entry.model
  const ops = of === 'operators'
  const [pick, setPick] = useState('ops')
  const tables = useMemo(() => Object.keys(TABLES).filter((t) => TABLES[t].some((k) => m.kind.includes(k))), [m])
  const table = tables.includes(pick) ? pick : tables[0] ?? 'ops'
  const other = traces.find((t) => t.id === against && t.id !== entry.id)

  const [from, to] = range ?? [0, Infinity]
  const rows = useMemo(() => {
    const stats = ops ? (x, a, b) => cpuStats(x, TABLES[table], a, b) : kernelStats
    const mine = stats(m, from, to)
    if (!other) { return mine }
    // Names are the only thing two traces share; ids are each trace's own.
    const theirs = new Map(stats(other.model).map((r) => [other.model.names[r.id], r]))
    const out = mine.map((r) => {
      const was = theirs.get(m.names[r.id])
      theirs.delete(m.names[r.id])
      return { ...r, was: was?.total ?? 0, wasCount: was?.count ?? 0, delta: r.total - (was?.total ?? 0) }
    })
    for (const [name, r] of theirs) {
      out.push({ ...r, id: `gone/${name}`, name, count: 0, total: 0, self: 0, max: 0, gpu: 0, mem: 0, cpuMem: 0, longest: -1, was: r.total, wasCount: r.count, delta: -r.total })
    }
    return out
  }, [m, other, ops, table, from, to])

  // Where no GPU was recorded, the CPU's memory is the memory that matters.
  const mem = rows.some((r) => r.mem) ? 'mem' : 'cpuMem'
  const hasMem = ops && rows.some((r) => r[mem])
  const all = rows.reduce((s, r) => s + (ops ? r.self : r.total), 0)
  const top = rows.reduce((s, r) => Math.max(s, ops ? r.self : r.total), 0)
  const q = filter.trim().toLowerCase()
  const key = !other && (sort === 'delta' || sort === 'was') ? 'total' : sort
  const value = (r) => (key === 'mean' ? r.total / (r.count || 1) : key === 'delta' ? Math.abs(r.delta) : r[key])
  const label = (r) => (r.name ? shortId(other.model, other.model.names.indexOf(r.name)) : shortId(m, r.id))
  const seen = rows
    .filter((r) => !q || (r.name ?? m.names[r.id]).toLowerCase().includes(q) || label(r).toLowerCase().includes(q))
    .sort((x, y) => value(y) - value(x))

  const th = { sorted: key, onSort: setSort }

  return (
    <div className="page">
      <div className="tl-bar">
        {ops && tables.length > 1 && (
          <div className="seg" role="group" aria-label="What to count">
            {tables.map((t) => <button key={t} className={t === table ? 'on' : ''} aria-pressed={t === table} onClick={() => setPick(t)}>{TABLE_LABEL[t]}</button>)}
          </div>
        )}
        <div className="find"><input type="search" placeholder="Filter by name" aria-label="Filter by name" value={filter} onChange={(e) => setFilter(e.target.value)} /></div>
        {traces.length > 1 && (
          <label className="pick">compare with
            <select value={other ? against : ''} onChange={(e) => { setAgainst(e.target.value); setSort(e.target.value ? 'delta' : 'total') }}>
              <option value="">nothing</option>
              {traces.filter((t) => t.id !== entry.id).map((t) => <option key={t.id} value={t.id}>{t.title}</option>)}
            </select>
          </label>
        )}
        {range && <button className="btn mini" onClick={() => setRange(null)} title="Count the whole trace again">Only the selected {time(range[1] - range[0])} ×</button>}
        <span className="muted num">{count(seen.length)} names, {time(all)}{ops ? ' of CPU time' : ' of GPU time'}</span>
      </div>
      <div className="card scroll">
        <table className="stats">
          <thead>
            <tr>
              <th>Name</th>
              <Th {...th} k="count">Calls</Th>
              <Th {...th} k="total">Total</Th>
              {ops && <Th {...th} k="self" title="Less what it called of the same sort">Self</Th>}
              {ops && <Th {...th} k="gpu" title="GPU work launched under it, from the same thread. Backward ops run on autograd's thread, not under a range around loss.backward().">GPU</Th>}
              {hasMem && <Th {...th} k={mem} title="Allocated less freed under it, on the same thread">{mem === 'mem' ? 'GPU memory' : 'CPU memory'}</Th>}
              <Th {...th} k="mean">Mean</Th>
              <Th {...th} k="max">Longest</Th>
              {other ? <><Th {...th} k="was">{other.title}</Th><Th {...th} k="delta">Change</Th></> : <th>{ops ? 'Share of self' : 'Share'}</th>}
            </tr>
          </thead>
          <tbody>
            {seen.slice(0, MAX).map((r) => (
              <tr key={r.id} className={r.longest >= 0 ? 'click' : ''} onClick={() => { if (r.longest >= 0) { reveal(r.longest); onTimeline() } }}>
                <td className="nm" title={r.name ?? m.names[r.id]}>{label(r)}</td>
                <td className="r num">{count(r.count)}</td>
                <td className="r num">{time(r.total)}</td>
                {ops && <td className="r num">{time(r.self)}</td>}
                {ops && <td className="r num">{time(r.gpu)}</td>}
                {hasMem && <td className="r num">{r[mem] < 0 ? '−' : ''}{bytes(Math.abs(r[mem]))}</td>}
                <td className="r num">{time(r.total / (r.count || 1))}</td>
                <td className="r num">{time(r.max)}</td>
                {other
                  ? <><td className="r num">{time(r.was)}</td><td className="r num">{r.delta > 0 ? '+' : ''}{time(r.delta)}</td></>
                  : <td className="share"><div className="bar" style={{ width: 70 * (ops ? r.self : r.total) / (top || 1) }} /><span className="num">{pct((ops ? r.self : r.total) / (all || 1))}</span></td>}
              </tr>
            ))}
          </tbody>
        </table>
        {seen.length > MAX && <p className="muted">The first {MAX}. Filter to see others.</p>}
      </div>
    </div>
  )
}
