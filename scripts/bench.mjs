// How fast a trace opens and moves, here and in Perfetto's own UI, in the same
// Chrome on the same machine.
//
//     npm run build && npm run bench -- TRACE...
//     npm run bench -- --only perfview TRACE...     # without going online
//
// Perfetto's UI is loaded from ui.perfetto.dev and warmed up on a public sample.
// The browser is then taken offline before it is given TRACE, so nothing in it
// can leave the machine. Its clock stops when it says it has a trace, ours when
// the timeline is on screen, so any doubt is in Perfetto's favour.

import { readFileSync, readdirSync, statSync } from 'node:fs'
import { basename, resolve } from 'node:path'

import { chromium } from 'playwright-core'
import { preview } from 'vite'

const args = process.argv.slice(2)
const only = args[0] === '--only' ? args.splice(0, 2)[1] : null
const SAMPLE = resolve('public/samples/kineto.json.gz')
const LIMIT = 280000

const APPS = {
  perfview: {
    ready: () => document.querySelector('.tl-canvas') && !document.querySelector('.loading'),
    failed: () => document.querySelector('.err')?.innerText,
    idle: () => new Promise((r) => { requestAnimationFrame(() => setTimeout(r, 0)) }),
    start: (url) => url,
  },
  perfetto: {
    ready: () => !!window.app?.trace,
    failed: () => document.querySelector('.pf-modal-dialog, .modal-dialog')?.innerText,
    idle: () => window.waitForPerfettoIdle(),
    start: () => 'https://ui.perfetto.dev/',
  },
}

/** Memory of the browser and everything it started, shared pages counted once. */
function memory(pid) {
  const parent = new Map()
  for (const p of readdirSync('/proc').filter((x) => /^\d+$/.test(x))) {
    try { parent.set(p, readFileSync(`/proc/${p}/stat`, 'utf8').replace(/^.*\) \S /, '').split(' ')[0]) } catch { /* gone */ }
  }
  const mine = (p) => p === String(pid) || (parent.has(p) && mine(parent.get(p)))
  let kb = 0
  for (const p of parent.keys()) {
    try { if (mine(p)) { kb += Number(/^Pss:\s+(\d+)/m.exec(readFileSync(`/proc/${p}/smaps_rollup`, 'utf8'))[1]) } } catch { /* gone */ }
  }
  return kb / 1024
}

async function run(name, url, trace) {
  const app = { ...APPS[name] }
  let peak = 0
  const server = await chromium.launchServer({ channel: 'chrome' })
  const watch = setInterval(() => { peak = Math.max(peak, memory(server.process().pid)) }, 250)
  const browser = await chromium.connect(server.wsEndpoint())
  try {
    const context = await browser.newContext({ viewport: { width: 1500, height: 900 } })
    const page = await context.newPage()
    const cdp = await context.newCDPSession(page)
    const open = async (file) => {
      const { root } = await cdp.send('DOM.getDocument')
      const { nodeId } = await cdp.send('DOM.querySelector', { nodeId: root.nodeId, selector: 'input[type=file]' })
      peak = 0
      const t = performance.now()
      await cdp.send('DOM.setFileInputFiles', { nodeId, files: [file] }) // by path: the file does not pass through this script
      const done = await Promise.race([
        page.waitForFunction(app.ready, null, { timeout: LIMIT, polling: 50 }).then(() => null),
        page.waitForFunction(app.failed, null, { timeout: LIMIT, polling: 500 }).then((h) => h.jsonValue(), () => null),
      ])
      if (done) { throw new Error(done.replace(/\s+/g, ' ').slice(0, 200)) }
      const ms = performance.now() - t
      await page.evaluate(app.idle)
      return ms
    }
    await page.goto(app.start(url))
    await page.waitForSelector('input[type=file]', { state: 'attached' })
    if (name === 'perfetto') { await page.waitForTimeout(3000); await open(SAMPLE); await context.setOffline(true); await page.evaluate(() => { window.app.trace && (window.__old = window.app.trace) }) }
    if (name === 'perfetto') { app.ready = () => !!window.app?.trace && window.app.trace !== window.__old }
    const ms = await open(trace)
    const mb = peak

    // Hold W for two seconds over the middle: frames drawn, and the longest wait for one.
    const box = { x: 900, y: 400 }
    await page.mouse.move(box.x, box.y)
    const frames = page.evaluate(() => new Promise((done) => {
      const at = []
      const t0 = performance.now()
      const f = (t) => { at.push(t); if (t - t0 < 2000) { requestAnimationFrame(f) } else { done(at.slice(1).map((x, i) => x - at[i])) } }
      requestAnimationFrame(f)
    }))
    for (let i = 0; i < 40; i++) { await page.keyboard.down('w'); await page.waitForTimeout(40) }
    await page.keyboard.up('w')
    const gaps = (await frames).sort((a, b) => a - b)
    return { ms, mb, fps: Math.round(1000 * gaps.length / gaps.reduce((a, b) => a + b, 0)), worst: gaps.at(-1) }
  } finally {
    clearInterval(watch)
    await browser.close()
    await server.close()
  }
}

const site = await preview({ preview: { port: 5195 } })
console.log('trace                               app        opens   peak mem   zooming   longest frame')
for (const f of args) {
  for (const name of Object.keys(APPS)) {
    if (only && name !== only) { continue }
    const label = `${basename(f).slice(0, 22)} ${(statSync(f).size / 1e6).toFixed(0)} MB`.padEnd(36) + name.padEnd(9)
    try {
      const r = await run(name, site.resolvedUrls.local[0], resolve(f))
      console.log(`${label}${(r.ms / 1000).toFixed(2).padStart(7)} s${r.mb.toFixed(0).padStart(8)} MB${String(r.fps).padStart(7)} fps${r.worst.toFixed(0).padStart(12)} ms`)
    } catch (e) { console.log(`${label}  failed: ${e.message.split('\n')[0]}`) }
  }
}
await site.close()
