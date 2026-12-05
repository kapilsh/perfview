import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'

import { bytes, count, pct, time } from './lib/format.js'
import { followSystem } from './lib/theme.js'
import { GROUPS, SAMPLES, sampleById } from './samples.js'
import { TABS, useStore } from './store.js'
import History from './components/History.jsx'
import Inspector from './components/Inspector.jsx'
import Stats from './components/Stats.jsx'
import Summary from './components/Summary.jsx'
import Timeline from './components/Timeline.jsx'

// Where the visitor is, in the hash (the site is static):
//   #/                      open a trace
//   #/examples              the examples
//   #/<tab>                 the open traces
//   #/example/<id>[/<tab>]  the same, for a shipped example: a link that works for others
function parseHash(h) {
  const p = h.replace(/^#\/?/, '').split('/').filter(Boolean)
  const example = p[0] === 'example' ? p[1] : null
  const tab = p[example ? 2 : 0]
  return { example, examples: p[0] === 'examples', tab: TABS.includes(tab) ? tab : example ? 'timeline' : null }
}
const listen = (fn) => { window.addEventListener('hashchange', fn); return () => window.removeEventListener('hashchange', fn) }
const useRoute = () => parseHash(useSyncExternalStore(listen, () => location.hash, () => ''))

const opening = new Set()
async function openExample(id) {
  const s = sampleById(id)
  if (!s || opening.has(id)) { return }
  opening.add(id)
  try {
    for (const [n, file] of s.files.entries()) {
      const res = await fetch(`${import.meta.env.BASE_URL}samples/${file}`)
      if (!res.ok) { throw new Error(`the server returned ${res.status}`) }
      const title = s.files.length > 1 ? file.replace(/\..*/, '') : s.title
      await useStore.getState().add({ name: file, blob: await res.blob() }, { title, exampleId: id, behind: n > 0 })
    }
  } catch (err) {
    useStore.setState({ loading: null, error: `${s.title}: ${err.message}` })
  } finally {
    opening.delete(id)
  }
}

export default function App() {
  const traces = useStore((s) => s.traces)
  const activeId = useStore((s) => s.activeId)
  const loading = useStore((s) => s.loading)
  const error = useStore((s) => s.error)
  const theme = useStore((s) => s.theme)
  const { add, setTheme, toggleTheme, dismissError } = useStore.getState()
  const route = useRoute()
  const input = useRef(null)
  const [over, setOver] = useState(false)
  const active = traces.find((t) => t.id === activeId)
  const tab = active ? route.tab : null

  useEffect(() => followSystem((t) => setTheme(t)), [setTheme])
  useEffect(() => {
    if (!route.example) { return }
    const { traces: all, activeId: on, activate } = useStore.getState()
    const open = all.filter((t) => t.exampleId === route.example)
    if (!open.length) { openExample(route.example) } else if (!open.some((t) => t.id === on)) { activate(open[0].id) }
  }, [route.example])
  useEffect(() => { document.title = active && tab ? `${active.title} — perfview` : 'perfview — PyTorch profiler traces' }, [active, tab])

  const go = useCallback((t) => { location.hash = route.example ? `#/example/${route.example}/${t}` : `#/${t}` }, [route.example])

  const openFiles = useCallback(async (files) => {
    let any = false
    dismissError()
    for (const f of files) { any = !!(await add(f, { behind: any })) || any }
    if (any && !parseHash(location.hash).tab) { location.hash = '#/timeline' }
  }, [add, dismissError])

  // Dropping files anywhere on the page opens them.
  useEffect(() => {
    const onOver = (e) => { e.preventDefault(); setOver(true) }
    const onLeave = (e) => { if (e.relatedTarget === null) { setOver(false) } }
    const onDrop = (e) => { e.preventDefault(); setOver(false); openFiles([...(e.dataTransfer?.files ?? [])]) }
    window.addEventListener('dragover', onOver)
    window.addEventListener('dragleave', onLeave)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('dragover', onOver)
      window.removeEventListener('dragleave', onLeave)
      window.removeEventListener('drop', onDrop)
    }
  }, [openFiles])

  const choose = () => input.current?.click()

  return (
    <div className={`app${over ? ' over' : ''}`}>
      <header className="top">
        <a className="brand" href="#/"><Mark />perf<span>view</span></a>
        {active && (
          <nav className="tabs">
            {TABS.map((t) => <button key={t} className={t === tab ? 'on' : ''} aria-current={t === tab ? 'page' : undefined} onClick={() => go(t)}>{t}</button>)}
          </nav>
        )}
        <div className="spacer" />
        {loading && <Progress {...loading} />}
        <a className={`btn${route.examples ? ' on' : ''}`} href="#/examples" aria-current={route.examples ? 'page' : undefined}>Examples</a>
        <button className="btn" onClick={choose}>Open trace</button>
        <ThemeToggle theme={theme} onToggle={toggleTheme} />
      </header>
      <input
        ref={input} type="file" multiple hidden
        accept=".json,.gz,.zst,.pftrace,.perfetto-trace,.pb"
        onChange={(e) => { openFiles([...e.target.files]); e.target.value = '' }}
      />

      {error && (
        <div className="err" role="alert">
          <button className="x" onClick={dismissError} aria-label="Dismiss">×</button>
          <b>Could not open</b> {error}
        </div>
      )}

      {tab ? (
        <div className="body">
          <Sidebar onAdd={choose} />
          <main className="main">
            {(tab === 'timeline' || tab === 'history') && (
              <div className="split">
                {tab === 'history' && <History key={active.id} m={active.model} />}
                <div className="main"><Timeline m={active.model} /><Inspector key={active.id} m={active.model} /></div>
              </div>
            )}
            {tab === 'summary' && <Summary key={active.id} m={active.model} onTimeline={() => go('timeline')} />}
            {(tab === 'kernels' || tab === 'operators') && <Stats key={tab} entry={active} of={tab} onTimeline={() => go('timeline')} />}
          </main>
        </div>
      ) : !loading && (route.examples ? <Examples open={traces.length} /> : <Home onPick={choose} open={traces.length} />)}
    </div>
  )
}

function Progress({ name, read, size }) {
  // A compressed file unpacks to more than its size, so this is read, not left.
  return <span className="loading num" role="status">Reading {name}{read > 0 && ` · ${bytes(read)}${read <= size ? ` of ${bytes(size)}` : ''}`}</span>
}

function Sidebar({ onAdd }) {
  const traces = useStore((s) => s.traces)
  const activeId = useStore((s) => s.activeId)
  const { activate, remove } = useStore.getState()
  return (
    <aside className="sidebar" aria-label="Open traces">
      <ul>
        {traces.map((t) => (
          <li key={t.id} className={t.id === activeId ? 'on' : ''}>
            <button className="pickt" aria-current={t.id === activeId ? 'true' : undefined} onClick={() => activate(t.id)} title={`${t.name}\n${bytes(t.bytes)}, read in ${time(t.parseMs * 1000)}`}>
              <span className="nm">{t.title}</span>
              <span className="meta num">{time(t.model.span)} · {count(t.model.n)} events</span>
            </button>
            <button className="x" onClick={() => remove(t.id)} title="Close" aria-label={`Close ${t.title}`}>×</button>
          </li>
        ))}
      </ul>
      <button className="btn" onClick={onAdd}>+ Add a trace</button>
    </aside>
  )
}

function Home({ onPick, open }) {
  return (
    <div className="home">
      <div className="drop">
        <div className="mid">
          <Mark />
          <h1>Drop a PyTorch profiler trace here</h1>
          <p>
            Kineto <code>.json</code> or cuspy <code>.pftrace</code>, gzipped or not, as big as you have. Drop several to
            switch between them. Files are read in your browser and never uploaded.
          </p>
          <p className="acts">
            <button className="btn primary" onClick={onPick}>Choose files</button>
            {open > 0 ? <a className="btn" href="#/timeline">Back to {open === 1 ? 'the open trace' : `${open} open traces`}</a> : <a className="btn" href="#/examples">Open an example</a>}
          </p>
          <div className="how">
            <h3>Recording one</h3>
            <pre>{`from torch.profiler import profile, schedule

with profile(schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
             with_stack=True, profile_memory=True,
             on_trace_ready=lambda p: p.export_chrome_trace("trace.json.gz")) as prof:
    for batch in loader:
        train_step(batch)
        prof.step()`}</pre>
          </div>
        </div>
      </div>
      <Footer />
    </div>
  )
}

function Examples({ open }) {
  return (
    <div className="home examples">
      <h1>Examples</h1>
      <p className="sub">
        Real captures from one GPU, each showing one thing. Every example has its own link, so you can share the one you
        are looking at.{open > 0 && <> <a href="#/timeline">Back to {open === 1 ? 'the open trace' : `${open} open traces`}</a>.</>}
      </p>
      {GROUPS.map(([id, label]) => (
        <section key={id}>
          <h3>{label}</h3>
          <div className="sample-grid">
            {SAMPLES.filter((s) => s.group === id).map((s) => (
              <a key={s.id} className="sample" href={`#/example/${s.id}`}>
                <b>{s.title}<span className="tag">{s.stats.format === 'pftrace' ? 'cuspy · pftrace' : 'Kineto · json'}</span></b>
                <span className="b">{s.blurb}</span>
                <span className="m num">{facts(s)}</span>
              </a>
            ))}
          </div>
        </section>
      ))}
      <Footer />
    </div>
  )
}

/** The numbers that tell one example from another, measured off the files. */
function facts({ files, stats: x }) {
  return [
    files.length > 1 && `${files.length} traces`,
    `${count(x.events)} events`,
    time(x.span),
    x.busy !== null && `GPU ${pct(x.busy)} busy`,
  ].filter(Boolean).join(' · ')
}

function Footer() {
  return <footer><a href="https://github.com/kapilsh/perfview">source</a><a href="https://www.kapilsharma.dev/">kapilsharma.dev</a></footer>
}

function ThemeToggle({ theme, onToggle }) {
  const label = `Switch to ${theme === 'light' ? 'dark' : 'light'} mode`
  return (
    <button className="btn icon" onClick={onToggle} title={label} aria-label={label}>
      <svg viewBox="0 0 24 24" aria-hidden="true">
        {theme === 'light'
          ? <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" />
          : <><circle cx="12" cy="12" r="4" /><path d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8" /></>}
      </svg>
    </button>
  )
}

/** A call and what it launched: the same artwork as public/favicon.svg. */
function Mark() {
  return (
    <svg className="mark" viewBox="0 0 32 32" aria-hidden="true">
      <g fill="var(--border-strong)"><rect x="5" y="6" width="22" height="5" rx="1.6" /><rect x="5" y="13.5" width="9" height="5" rx="1.6" /></g>
      <g fill="var(--brand)"><rect x="11" y="21" width="10" height="5" rx="1.6" /><rect x="22.5" y="21" width="4.5" height="5" rx="1.6" /></g>
    </svg>
  )
}
