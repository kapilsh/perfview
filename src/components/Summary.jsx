import { Fragment, useMemo } from 'react'

import { fill } from '../lib/colors.js'
import { bytes, count, pct, time } from '../lib/format.js'
import { G } from '../lib/kinds.js'
import { busyIn, devices, gpuMix, idleGaps, outOfMemory, short, steps, waitTime } from '../lib/model.js'
import { coverage } from '../lib/coverage.js'
import { useStore } from '../store.js'

const MIX = [['compute', 'Compute', 0], ['comm', 'Communication', 1], ['memory', 'Copies and memsets', 2]]

export default function Summary({ m, onTimeline }) {
  const theme = useStore((s) => s.theme)
  const { reveal, setRange, setView } = useStore.getState()
  const x = useMemo(() => {
    const ds = devices(m)
    const peak = m.counters.filter((c) => /memory allocated/.test(c.name)).map((c) => c.val.reduce((a, b) => Math.max(a, b), 0))
    return {
      ds, peak: peak.length ? Math.max(...peak) : null, oom: outOfMemory(m), mix: gpuMix(m), wait: waitTime(m), steps: steps(m),
      busy: ds.map((d) => busyIn(d, 0, m.span) / m.span),
      gaps: ds.flatMap((d) => idleGaps(m, d).map((g) => ({ ...g, gpu: d.id }))).sort((a, b) => b.end - b.start - (a.end - a.start)).slice(0, 10),
    }
  }, [m])
  const total = x.mix.compute + x.mix.comm + x.mix.memory
  const busy = x.busy.reduce((a, b) => a + b, 0) / (x.busy.length || 1)
  const hasPython = m.tracks.some((t) => t.group === G.python)

  /** Show a stretch of time on the timeline. */
  const go = (a, b) => {
    const pad = (b - a) * 0.6
    setView(a - pad, b + pad)
    setRange([a, b])
    onTimeline()
  }

  return (
    <div className="page">
      <div className="tiles">
        <Tile k="Trace length" v={time(m.span)} n={`${count(m.n)} events`} />
        {x.ds.length > 0 && <Tile k="GPU busy" v={pct(busy)} n={x.ds.length > 1 ? `average of ${x.ds.length} GPUs` : `${time(m.span * (1 - busy))} idle`} />}
        <Tile k="CPU waiting for GPU" v={pct(x.wait / m.span)} n={`${time(x.wait)} in synchronize calls`} />
        {x.peak !== null && <Tile k="Peak memory" v={bytes(x.peak)} n="allocated by PyTorch" />}
        <Tile k="Recorded on" v={m.meta.deviceProperties?.[0]?.name?.replace('NVIDIA ', '') ?? (x.ds.length ? `${x.ds.length} GPU` : 'CPU')} n={[m.format === 'pftrace' ? 'Perfetto pftrace' : 'Chrome JSON', m.meta.distributedInfo && `rank ${m.meta.distributedInfo.rank} of ${m.meta.distributedInfo.world_size}`].filter(Boolean).join(' · ')} />
      </div>
      {m.warnings.map((w) => <p key={w} className="note">{w}</p>)}
      {x.oom.length > 0 && (
        <p className="note">
          {x.oom.length === 1 ? 'An allocation' : `${count(x.oom.length)} allocations`} failed: out of memory.{' '}
          <button className="linkish" onClick={() => { reveal(x.oom[0]); onTimeline() }}>The first, at {time(m.ts[x.oom[0]])}: {short(m, x.oom[0])}</button>
        </p>
      )}

      {total > 0 && (
        <section className="card">
          <h3>GPU time, {time(total)}</h3>
          <div className="mix">{MIX.map(([k, , c]) => x.mix[k] > 0 && <div key={k} style={{ flexGrow: x.mix[k], background: fill[theme][c] }} />)}</div>
          <div className="legend">{MIX.filter(([k]) => x.mix[k] > 0).map(([k, label, c]) => <span key={k}><i style={{ background: fill[theme][c] }} />{label} {pct(x.mix[k] / total)} · {time(x.mix[k])}</span>)}</div>
        </section>
      )}

      {x.gaps.length > 0 && (
        <section className="card">
          <h3>Longest GPU gaps</h3>
          <p className="sub">When the GPU had nothing to run, and what the main thread was doing instead.</p>
          <table>
            <thead><tr><th className="r">Idle</th><th className="r">At</th>{x.ds.length > 1 && <th>GPU</th>}<th>Main thread</th></tr></thead>
            <tbody>
              {x.gaps.map((g) => (
                <tr key={`${g.gpu}/${g.start}`} className="click" onClick={() => go(g.start, g.end)}>
                  <td className="r num">{time(g.end - g.start)}</td>
                  <td className="r num">{time(g.start)}</td>
                  {x.ds.length > 1 && <td>{g.gpu}</td>}
                  <td>{g.cause >= 0
                    ? <button className="linkish" title={m.names[m.name[g.cause]]} onClick={(e) => { e.stopPropagation(); reveal(g.cause); onTimeline() }}>{short(m, g.cause)}</button>
                    : <span className="muted">{hasPython ? 'no single thing' : 'nothing recorded; with_stack=True would show the Python'}</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {x.steps.length > 0 && (
        <section className="card">
          <h3>Steps</h3>
          <table>
            <thead><tr><th>Step</th><th className="r">Duration</th><th className="r">GPU busy</th></tr></thead>
            <tbody>
              {x.steps.map((s) => (
                <tr key={s.i} className="click" onClick={() => go(s.start, s.end)}>
                  <td className="num">{s.step}</td>
                  <td className="r num">{time(s.end - s.start)}</td>
                  <td className="r num">{x.ds.length ? pct(x.ds.reduce((n, d) => n + busyIn(d, s.start, s.end), 0) / x.ds.length / (s.end - s.start)) : '--'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      <Contents m={m} />
    </div>
  )
}

/** The rest of what the file says, and an account of every record in it. */
function Contents({ m }) {
  const rows = useMemo(() => coverage(m), [m])
  const meta = Object.entries(m.meta)
  return (
    <section className="card">
      <h3>In this file</h3>
      <div className="cols">
        <table>
          <thead><tr><th>Record</th><th className="r">Count</th><th>Where it is shown</th></tr></thead>
          <tbody>
            {rows.map((r) => <tr key={r.what}><td>{r.what}</td><td className="r num">{count(r.n)}</td><td>{r.where ?? <b>not shown</b>}</td></tr>)}
          </tbody>
        </table>
        <dl className="meta">
          {m.wallStart !== null && <><dt>started</dt><dd>{new Date(m.wallStart / 1000).toLocaleString()}</dd></>}
          {m.marks.map((x) => <Fragment key={`${x.name}${x.ts}`}><dt>{x.name}</dt><dd className="num">{x.dur ? `${time(x.dur)} from ` : 'at '}{signed(x.ts)}</dd></Fragment>)}
          {meta.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v && typeof v === 'object' ? <details><summary>{Array.isArray(v) ? `${v.length} listed` : 'details'}</summary><pre>{JSON.stringify(v, null, 2)}</pre></details> : String(v)}</dd></Fragment>)}
        </dl>
      </div>
    </section>
  )
}
const signed = (us) => (us < 0 ? `−${time(-us)}` : time(us))

function Tile({ k, v, n }) {
  return <div className="tile"><div className="k">{k}</div><div className="v">{v}</div><div className="n" title={n}>{n}</div></div>
}
