// File in, model out. Runs in a worker (loadWorker.js) and, in tests, in node.

import { assemble } from './assemble.js'
import { Builder, merge } from './builder.js'
import { ChromeParser } from './chromeTrace.js'
import { parsePftrace } from './pftrace.js'
import { concat, openSource, piecesOf, readText, sizeOf, textBuffers } from './source.js'

/**
 * @param {Blob} blob
 * @param {{progress?: (bytes: number) => void, readers?: number, read?: typeof readPart}} [o]
 *   `readers`: how many parts to read big JSON in; `read`: what reads one (loadWorker.js
 *   gives each a thread)
 */
export async function loadTrace(blob, { progress = () => {}, readers = 1, read = readPart } = {}) {
  const src = await openSource(blob)
  let part, args
  if (src.format === 'json') {
    ({ part, text: args } = await readJson(src.compressed ? unpacked(src.chunks) : split(blob, readers), read, progress))
  } else {
    const b = new Builder()
    args = await parsePftrace(concat(await all(src.chunks, progress)), b)
    part = b.part()
  }
  for (const [what, n] of part.tally) {
    if (what.startsWith('"')) { part.warnings.push(`${n} ${what} are not shown: PyTorch does not write them, and this viewer does not read them.`) }
  }
  const model = assemble(part)
  model.format = src.format
  model.args = args // args are read back from the text when an event is clicked
  return model
}

async function all(chunks, progress) {
  const out = []
  let n = 0
  for await (const c of chunks) { out.push(c); progress(n += c.length) }
  return out
}

/** A file in parts that each seem to start at an event (but for the first). */
async function* split(text, count) {
  let from = 0
  for (let i = 1; i < count; i++) {
    const at = Math.floor(text.size * i / count)
    const found = at > from ? eventIn(await readText(text, at, at + NEAR)) : 0
    if (found) { yield text.slice(from, at + found); from = at + found }
  }
  yield text.slice(from)
}

/** The same from a decompressor, as the text comes out of it. */
async function* unpacked(chunks) {
  let held = [], size = 0, total = 0
  for await (const c of chunks) {
    total += c.length
    // Parts grow with the file, so that there are never very many.
    const cut = size > Math.max(48e6, total / 8) ? eventIn(c.subarray(0, NEAR)) : 0
    if (cut) {
      held.push(c.slice(0, cut)) // a copy, as the rest goes to another thread
      yield held
      held = []
      size = 0
    }
    held.push(c.subarray(cut))
    size += c.length - cut
  }
  yield held
}

const NEAR = 1 << 18
/** Where an event seems to start in some text, or 0. */
function eventIn(bytes) {
  const m = /\}\s*,\s*(?=\{\s*"(?:ph|name|cat|pid|tid|ts)")/.exec(new TextDecoder('latin1').decode(bytes))
  return m ? m.index + m[0].length : 0
}

/**
 * Read the event list in several parts at once. The cuts are guesses at where
 * an event starts, but checked ones: the first part starts where the file does,
 * so if it ends exactly between two events the second starts on one too, and so
 * on down the line. If any does not, the file is read again in one go.
 */
async function readJson(list, read, progress) {
  const jobs = [], done = []
  let origin, from = 0, held = null
  const start = (text, last) => {
    const i = jobs.length, size = sizeOf(text)
    jobs.push(read({ text, from, last, origin }, (n) => { done[i] = n; progress(done.reduce((a, b) => a + b, 0)) }))
    jobs[i].catch(() => {}) // it is heard from below, with the others
    from += size
  }
  for await (const text of list) {
    if (held) { start(held, false) } else { origin = await originOf(text) }
    held = text
  }
  start(held, true)
  let got = await Promise.all(jobs)
  const texts = got.map((g) => g.text)
  let text = Array.isArray(texts[0]) ? texts.flat() : new Blob(texts) // slices of the file, so not a copy
  if (!got.every((g) => g.part)) {
    got = [await read({ text, from: 0, last: true, origin }, progress)]
    text = got[0].text
  }
  const part = merge(got.map((g) => g.part))
  const epoch = Number(part.meta.baseTimeNanoseconds ?? 0) / 1000 + (part.origin ?? 0)
  if (epoch > 1e15) { part.epochUs = epoch } // i.e. after 2001: a real date
  return { part, text }
}

/** One part, or null if it does not end between two events; and its text back, to keep. */
export async function readPart({ text, from, last, origin }, progress) {
  const b = new Builder()
  b.origin = origin
  const p = new ChromeParser(b, from)
  let n = 0
  for await (const c of piecesOf(text)) {
    p.push(c)
    progress(n += c.length)
  }
  if (!last && !p.between()) { return { part: null, text } }
  p.finish(last)
  return { part: b.part(), text }
}

/** The whole microseconds of the first event: what every part counts from. */
async function originOf(text) {
  for (let n = 1 << 20; ; n *= 4) {
    const b = new Builder()
    new ChromeParser(b).push(await readText(text, 0, n))
    if (b.origin !== null || n >= sizeOf(text)) { return b.origin }
  }
}

/** The buffers to hand over rather than copy when a model changes threads. */
export function buffersOf(m) {
  const own = [...Object.values(m).filter(ArrayBuffer.isView).map((a) => a.buffer), ...textBuffers(m.args)]
  for (const c of m.counters) { own.push(c.ts.buffer, c.val.buffer) }
  return own
}
