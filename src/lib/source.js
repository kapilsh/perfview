// Opening a trace file: undo the compression, work out the format, and hand
// the bytes on in pieces. A profile of a few training steps with stacks is
// gigabytes of JSON, far past the longest string a browser can hold, so the
// file is never read whole.

const PIECE = 8 << 20

/** Yields Uint8Array pieces of at least a few MB (but for the last). */
async function* pieces(blob) {
  const magic = new Uint8Array(await blob.slice(0, 4).arrayBuffer())
  if (magic[0] === 0x1f && magic[1] === 0x8b) {
    yield* gathered(blob.stream().pipeThrough(new DecompressionStream('gzip')))
  } else if (magic[0] === 0x28 && magic[1] === 0xb5 && magic[2] === 0x2f && magic[3] === 0xfd) {
    const { Decompress } = await import('fzstd')
    let out = []
    const z = new Decompress((c) => { out.push(c.slice()) }) // it may use that memory again
    for (let o = 0; o < blob.size; o += PIECE) {
      const c = new Uint8Array(await blob.slice(o, o + PIECE).arrayBuffer())
      z.push(c, o + PIECE >= blob.size)
      if (out.length) { yield concat(out); out = [] }
    }
  } else if (magic[0] === 0x50 && magic[1] === 0x4b) {
    throw new Error('this is a .zip archive; extract the trace inside it first')
  } else {
    yield* piecesOf(blob)
  }
}

// A decompressor hands out 64 KB at a time; parsing costs less in big pieces.
async function* gathered(stream) {
  let held = [], size = 0
  const reader = stream.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) { break }
    held.push(value)
    size += value.length
    if (size >= PIECE) { yield concat(held); held = []; size = 0 }
  }
  if (size) { yield concat(held) }
}

export function concat(parts) {
  if (parts.length === 1) { return parts[0] }
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0))
  let o = 0
  for (const p of parts) { out.set(p, o); o += p.length }
  return out
}

// The text of a trace is either the file itself, a Blob, or the list of pieces it
// was unpacked into. Not a Blob of those: Chrome loses what is in them when they
// are made faster than it can move them to disk, from about 500 MB.

export const sizeOf = (text) => (Array.isArray(text) ? text.reduce((n, c) => n + c.length, 0) : text.size)

/** Bytes from..to of a text. */
export async function readText(text, from, to) {
  if (!Array.isArray(text)) { return new Uint8Array(await text.slice(from, to).arrayBuffer()) }
  const out = []
  let at = 0
  for (const c of text) {
    if (at < to && at + c.length > from) { out.push(c.subarray(Math.max(0, from - at), to - at)) }
    at += c.length
  }
  return concat(out)
}

/** All of a text, a few MB at a time. */
export async function* piecesOf(text) {
  if (Array.isArray(text)) { yield* text; return }
  for (let o = 0; o < text.size; o += PIECE) { yield readText(text, o, o + PIECE) }
}

/** What to hand over, rather than copy, when a text changes threads. */
export const textBuffers = (text) => (Array.isArray(text) ? text.map((c) => c.buffer) : [])

/** 'json', 'pftrace', or null, from the first bytes of the (decompressed) trace. */
export function sniff(bytes) {
  const head = new TextDecoder('latin1').decode(bytes.subarray(0, 256))
  // A pftrace starts with 0x0a, which is also a newline, so JSON has to look
  // like JSON for more than its first character.
  if (/^(\xef\xbb\xbf)?\s*(\{\s*"|\[\s*(\{|\])|\{\s*\})/.test(head)) { return 'json' }
  return bytes[0] === 0x0a ? 'pftrace' : null
}

/**
 * @param {Blob} blob
 * @returns {Promise<{format: string, compressed: boolean, chunks: AsyncGenerator<Uint8Array>}>}
 */
export async function openSource(blob) {
  const it = pieces(blob)
  const first = await it.next()
  if (first.done) { throw new Error('the file is empty') }
  const format = sniff(first.value)
  if (!format) { throw new Error('not a PyTorch profiler trace: expected Chrome trace JSON or a Perfetto .pftrace') }
  async function* chunks() { yield first.value; yield* it }
  const m = new Uint8Array(await blob.slice(0, 2).arrayBuffer())
  return { format, compressed: (m[0] === 0x1f && m[1] === 0x8b) || (m[0] === 0x28 && m[1] === 0xb5), chunks: chunks() }
}
