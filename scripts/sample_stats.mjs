// Measures the examples for their cards, into src/samples.stats.json: npm run samples
import { openAsBlob, writeFileSync } from 'node:fs'

import { loadTrace } from '../src/lib/load.js'
import { busyIn, devices } from '../src/lib/model.js'

export async function sampleStats(samples) {
  const out = {}
  for (const s of samples) {
    const ms = []
    for (const f of s.files) { ms.push(await loadTrace(await openAsBlob(new URL(`../public/samples/${f}`, import.meta.url)))) }
    const busy = ms.flatMap((m) => devices(m).map((d) => busyIn(d, 0, m.span) / m.span))
    out[s.id] = {
      format: ms[0].format,
      events: ms.reduce((n, m) => n + m.n, 0),
      span: Math.round(Math.max(...ms.map((m) => m.span))),
      busy: busy.length ? Math.round((busy.reduce((a, b) => a + b, 0) / busy.length) * 1000) / 1000 : null,
    }
  }
  return out
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const { SAMPLES } = await import('../src/samples.js')
  writeFileSync(new URL('../src/samples.stats.json', import.meta.url), `${JSON.stringify(await sampleStats(SAMPLES), null, 2)}\n`)
}
