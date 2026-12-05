// Use the built site in a real browser: every tab of every example, and the
// things that tie views together. Fails on anything logged as an error.
//
//     npm run build && npm run smoke [-- DIR]    # DIR: save a screenshot of each
//
// Needs Chrome installed (GitHub's runners have it).

import assert from 'node:assert/strict'
import { createWriteStream, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { createGzip } from 'node:zlib'

import { chromium } from 'playwright-core'
import { preview } from 'vite'

import { SAMPLES } from '../src/samples.js'

function* bigTrace(n) {
  const pad = 'x'.repeat(20000)
  yield '{"traceEvents":['
  for (let i = 0; i < n; i++) {
    yield `${i ? ',' : ''}\n{"ph":"X","cat":"cpu_op","name":"op","pid":1,"tid":1,"ts":${i * 10},"dur":5,"args":{"which":"mark ${i}","pad":"${pad}"}}`
  }
  yield ']}'
}

const shots = process.argv[2]
const server = await preview({ preview: { port: 5197 } })
const url = server.resolvedUrls.local[0]
const browser = await chromium.launch({ channel: 'chrome' })
const page = await browser.newPage({ viewport: { width: 1500, height: 900 }, colorScheme: 'dark' })
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
page.on('console', (m) => { if (m.type() === 'error') { errors.push(m.text()) } })
const shot = async (name) => { if (shots) { await page.screenshot({ path: `${shots}/${name}.png` }) } }
const text = (sel) => page.locator(sel).first().innerText()
const tab = (name) => page.locator('.tabs button', { hasText: name }).click()

try {
  await page.goto(url)
  await page.waitForSelector('.drop')
  await shot('home')
  await page.locator('.top a', { hasText: 'Examples' }).click()
  await page.waitForSelector('.sample-grid')
  if (await page.locator('.sample').count() !== SAMPLES.length) { throw new Error('an example has no card') }
  await shot('examples')
  for (const s of SAMPLES) {
    await page.goto(`${url}#/example/${s.id}`)
    await page.reload()
    await page.waitForFunction((n) => document.querySelectorAll('.sidebar li').length === n, s.files.length)
    for (const t of await page.locator('.tabs button').allInnerTexts()) {
      await tab(t)
      await page.waitForTimeout(250)
      await shot(`${s.id}-${t.toLowerCase()}`)
    }
  }

  // Each trace has its own view, and keeps its place in it.
  await page.goto(`${url}#/example/ddp`)
  await page.reload()
  await page.waitForFunction(() => document.querySelectorAll('.sidebar li').length === 2)
  const zoomOut = page.locator('.tl-bar .btn', { hasText: 'Zoom out' })
  const trace = (n) => page.locator('.pickt').nth(n).click()
  assert.equal(await text('.sidebar li.on .nm'), 'ddp-rank0', 'the first of several is the one to see')
  await page.locator('.tl-canvas').hover()
  await page.keyboard.press('w')
  assert.ok(await zoomOut.isEnabled())
  await trace(1)
  assert.ok(!await zoomOut.isEnabled(), 'zooming one trace leaves the other alone')
  await shot('ddp-second')
  await trace(0)
  assert.ok(await zoomOut.isEnabled(), 'and is still there on the way back')

  // History and the timeline follow each other.
  await page.goto(`${url}#/example/training/history`)
  await page.reload()
  await page.waitForSelector('.hrow')
  await page.locator('.hist-list').evaluate((el) => { el.scrollTop = el.scrollHeight / 2 })
  await page.waitForTimeout(100)
  const row = page.locator('.hrow').nth(5)
  const name = await row.locator('.nm').innerText()
  await row.click()
  assert.equal(await text('.insp h2'), name, 'a click in History selects the event')
  assert.equal(await text('.hrow.on .nm'), name)
  assert.ok(await page.locator('.tl-bar .btn', { hasText: 'Zoom out' }).isEnabled(), 'and takes the timeline there')
  await page.locator('.hist-list').press('ArrowDown')
  assert.notEqual(await page.locator('.hrow.on').getAttribute('title'), null)
  await page.keyboard.press('Escape')
  await page.locator('.tl-bar .btn', { hasText: 'Zoom out' }).click()
  const box = await page.locator('.tl-canvas').boundingBox()
  const gpu = await page.locator('.lb.thread', { hasText: 'GPU 0' }).first().boundingBox()
  await page.mouse.click(box.x + box.width * 0.5, gpu.y + 28) // its kernels, under their ranges
  await page.waitForSelector('.hrow.on')
  assert.equal(await text('.hrow.on .nm'), await text('.insp h2'), 'a click on the timeline finds the event in History')
  await shot('history-from-timeline')

  // Small compressed, 700 MB not: read on several threads, and all still there after.
  const dir = mkdtempSync(join(tmpdir(), 'perfview-'))
  try {
    const big = join(dir, 'big.json.gz')
    await pipeline(Readable.from(bigTrace(35000)), createGzip({ level: 1 }), createWriteStream(big))
    await page.goto(url)
    await page.reload()
    await page.locator('input[type=file]').first().setInputFiles(big)
    await page.waitForSelector('.tl-canvas', { timeout: 60000 })
    await tab('History')
    for (const [at, mark] of [['Home', 'mark 0'], ['End', 'mark 34999']]) {
      await page.locator('.hist-list').evaluate((el, end) => { el.scrollTop = end ? el.scrollHeight : 0 }, at === 'End')
      await page.waitForTimeout(150)
      await page.locator('.hrow')[at === 'End' ? 'last' : 'first']().click()
      await page.locator('.insp', { hasText: mark }).waitFor({ timeout: 5000 })
    }
  } finally {
    rmSync(dir, { recursive: true })
  }
  assert.deepEqual(errors, [])
  console.log('smoke: ok')
} finally {
  await browser.close()
  await server.close()
}
