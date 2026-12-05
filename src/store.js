import { create } from 'zustand'

import { LAYER_OF, blocks } from './lib/layout.js'
import { isLaunch } from './lib/kinds.js'
import { trackOf, workOf } from './lib/model.js'
import { applyTheme, initialTheme } from './lib/theme.js'

export const TABS = ['timeline', 'history', 'summary', 'kernels', 'operators']

const newId = () => Math.random().toString(36).slice(2, 8)

/** Parse in a worker, so the page stays live while gigabytes go by. */
function parse(blob, onRead) {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL('./lib/loadWorker.js', import.meta.url), { type: 'module' })
    const done = (fn, v) => { w.terminate(); fn(v) }
    w.onmessage = ({ data }) => {
      if (data.model) { done(resolve, data.model) } else if (data.error) { done(reject, new Error(data.error)) } else { onRead(data.read) }
    }
    w.onerror = (e) => done(reject, new Error(e.message || 'the browser ran out of memory reading it'))
    w.postMessage({ blob })
  })
}

// Where one is in a trace. Each has its own, put away while another is on screen.
const FRESH = {
  view: null, // [from, to] in microseconds, or null for all of it
  range: null, // a selected stretch of time
  selected: null, // an event
  folds: {}, // {thread: folded}, where the user has chosen
}
const place = ({ view, range, selected, folds }) => ({ view, range, selected, folds })
const goTo = (s, id) => (id === s.activeId ? {} : { activeId: id, places: { ...s.places, [s.activeId]: place(s) }, ...(s.places[id] ?? FRESH) })

export const useStore = create((set, get) => ({
  traces: [], // {id, name, title, exampleId, bytes, parseMs, model}
  activeId: null, // the one on screen: everything below is about it
  ...FRESH,
  places: {}, // {id: the same four, for the others}
  loading: null, // {name, read, size}
  error: null,
  theme: initialTheme(),

  layers: { ranges: true, modules: true, ops: true, python: false, counters: true, allocs: false, extra: false },
  query: '',

  setTheme: (theme, remember = false) => { applyTheme(theme, remember); set({ theme }) },
  toggleTheme: () => get().setTheme(get().theme === 'light' ? 'dark' : 'light', true),
  dismissError: () => set({ error: null }),

  setView: (a, b) => set((s) => {
    const domain = modelOf(s).span
    // No closer than 50 ns across, no further out than everything.
    const w = Math.min(domain, Math.max(0.05, b - a))
    const mid = (a + b) / 2
    const from = Math.min(Math.max(0, mid - w / 2), domain - w)
    return { view: w >= domain ? null : [from, from + w] }
  }),
  setRange: (range) => set({ range, selected: null }),
  select: (selected) => set({ selected, range: null }),
  clear: () => set({ selected: null, range: null }),
  setQuery: (query) => set({ query }),
  toggleLayer: (k) => set((s) => ({ layers: { ...s.layers, [k]: !s.layers[k] } })),
  fold: (key, folded) => set((s) => ({ folds: { ...s.folds, [key]: folded } })),

  /**
   * Select an event and bring it into view. `how`: 'zoom' makes it fill half the
   * window; 'keep' only pans, and only if it must; 'see' also zooms in on one
   * that would be too thin to make out. The launch of a CUDA graph is seen with
   * all it started, which can be well after.
   */
  reveal: (i, how = 'zoom') => {
    const s = get(), m = modelOf(s)
    const a = m.ts[i], d = Math.max(m.dur[i], 0.2)
    const [from, to] = s.view ?? [0, m.span]
    // Show the row it is on, if that was hidden or folded away.
    const t = trackOf(m, i)
    const folded = s.folds[t.thread] ?? blocks(m).find((b) => b.id === t.thread).quiet
    const layer = LAYER_OF[t.group]
    set({
      selected: i, range: null,
      layers: layer in s.layers && !s.layers[layer] ? { ...s.layers, [layer]: true } : s.layers,
      folds: folded ? { ...s.folds, [t.thread]: false } : s.folds,
    })
    const graph = isLaunch(m.kind[i]) && how !== 'keep' ? workOf(m, i) : []
    if (graph.length > 1) {
      const end = graph.reduce((x, e) => Math.max(x, m.ts[e] + m.dur[e]), a + d)
      s.setView(a - (end - a) * 0.05, end + (end - a) * 0.05)
      return
    }
    const w = to - from
    const thin = how === 'see' && d < w / 250
    if (how === 'zoom' || d > w) { s.setView(a - d * 0.5, a + d * 1.5) } else if (thin || a < from || a + d > to) {
      const half = (thin ? Math.max(d * 20, 50) : w) / 2
      s.setView(a + d / 2 - half, a + d / 2 + half)
    }
  },

  activate: (id) => set((s) => goTo(s, id)),

  /**
   * @param {File|{name: string, blob: Blob}} file
   * @param as {title, exampleId}, and `behind`: do not switch to it
   */
  add: async (file, as = {}) => {
    const blob = file.blob ?? file
    const t0 = performance.now()
    set({ loading: { name: as.title ?? file.name, read: 0, size: blob.size } })
    try {
      const model = await parse(blob, (read) => set((s) => ({ loading: s.loading && { ...s.loading, read } })))
      const entry = {
        id: newId(), name: file.name, title: as.title ?? titleOf(file.name, model), exampleId: as.exampleId ?? null,
        bytes: blob.size, parseMs: performance.now() - t0, model,
      }
      set((s) => ({ traces: [...s.traces, entry], loading: null, ...(as.behind && s.activeId ? {} : goTo(s, entry.id)) }))
      return entry.id
    } catch (err) {
      // One of several may fail: keep what was said about the others.
      const said = `${file.name}: ${err.message}`
      set((s) => ({ loading: null, error: s.error ? `${s.error}\n${said}` : said }))
      return null
    }
  },

  remove: (id) => set((s) => {
    const i = s.traces.findIndex((t) => t.id === id)
    const traces = s.traces.filter((t) => t.id !== id)
    const next = id === s.activeId ? goTo(s, (traces[i] ?? traces[i - 1])?.id ?? null) : {}
    const places = { ...(next.places ?? s.places) }
    delete places[id]
    return { traces, ...next, places }
  }),
}))

const modelOf = (s) => s.traces.find((t) => t.id === s.activeId).model

/** `host_1234.1756809104840782823.pt.trace.json` is a name only a script could love. */
function titleOf(name, m) {
  const rank = m.meta.distributedInfo?.rank
  const base = name.replace(/\.(gz|zst)$/, '').replace(/(\.pt)?(\.trace)?\.(json|pftrace|perfetto-trace)$/, '').replace(/\.\d{16,}$/, '')
  return rank !== undefined && !/rank/i.test(base) ? `rank ${rank} · ${base}` : base
}
