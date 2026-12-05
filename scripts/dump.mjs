// Every event as the viewer understands it, one JSON line each, for verify.py.
import { openAsBlob } from 'node:fs'

import { KIND_LABEL } from '../src/lib/kinds.js'
import { loadTrace } from '../src/lib/load.js'
import { busyIn, devices, launchOf, parents } from '../src/lib/model.js'

const m = await loadTrace(await openAsBlob(process.argv[2]))
let out = JSON.stringify({ format: m.format, span: m.span, gpus: devices(m).map((d) => [d.id, busyIn(d, 0, m.span)]) })
for (const t of m.tracks) {
  const { pid, tid, gpu } = m.threads[t.thread]
  for (let i = t.lo; i < t.hi; i++) {
    const up = parents(m, i).at(-1) ?? -1
    const by = gpu ? launchOf(m, i) : -1
    out += '\n' + JSON.stringify([i, String(pid), String(tid), t.group, KIND_LABEL[m.kind[i]], m.names[m.name[i]], Math.round(m.ts[i] * 1000), Math.round(m.dur[i] * 1000), up, by])
    if (out.length > 1 << 22) { process.stdout.write(out); out = '' }
  }
}
process.stdout.write(out + '\n')
