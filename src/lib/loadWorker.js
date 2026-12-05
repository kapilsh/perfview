// The thread a trace is loaded on. It starts more of itself to read big JSON.

import { buffersOf, loadTrace, readPart } from './load.js'
import { textBuffers } from './source.js'

const BIG = 48e6 // bytes worth starting another thread for
const MOST = Math.max(1, Math.min(8, (navigator.hardwareConcurrency ?? 4) - 1))

// Threads are kept for the next part, warm. They end when this one does.
const idle = [], queue = []
let started = 0

/** readPart, on a thread of its own. */
function elsewhere(job, progress) {
  return new Promise((resolve, reject) => {
    queue.push({ job, progress, resolve, reject })
    next()
  })
}

function next() {
  if (!queue.length || (!idle.length && started === MOST)) { return }
  const w = idle.pop() ?? (started++, new Worker(new URL('./loadWorker.js', import.meta.url), { type: 'module' }))
  const { job, progress, resolve, reject } = queue.shift()
  w.onmessage = ({ data }) => {
    if (data.read !== undefined) { progress(data.read); return }
    if (data.error) { reject(new Error(data.error)) } else { resolve(data.got) }
    idle.push(w)
    next()
  }
  w.onerror = (e) => reject(new Error(e.message || 'the browser ran out of memory reading it'))
  w.postMessage({ job }, textBuffers(job.text))
}

self.onmessage = async ({ data }) => {
  const progress = (read) => self.postMessage({ read })
  try {
    if (data.job) {
      const got = await readPart(data.job, progress)
      const cols = got.part ? Object.values(got.part.cols).map((c) => c.buffer) : []
      self.postMessage({ got }, [...cols, ...textBuffers(got.text)])
      return
    }
    const readers = Math.min(MOST, Math.ceil(data.blob.size / BIG))
    // A file that was not worth splitting is quicker here than on a new thread.
    const read = (job, tell) => (job.from === 0 && job.last ? readPart : elsewhere)(job, tell)
    const model = await loadTrace(data.blob, { progress, readers, read })
    self.postMessage({ model }, buffersOf(model))
  } catch (err) {
    self.postMessage({ error: err.message ?? String(err) })
  }
}
