const TiB = 1024 ** 4, GiB = 1024 ** 3, MiB = 1024 ** 2, KiB = 1024

export function bytes(n) {
  if (n == null || Number.isNaN(n)) { return '--' }
  const a = Math.abs(n)
  if (a >= TiB) { return `${(n / TiB).toFixed(a >= 10 * TiB ? 1 : 2)} TiB` }
  if (a >= GiB) { return `${(n / GiB).toFixed(a >= 10 * GiB ? 1 : 2)} GiB` }
  if (a >= MiB) { return `${(n / MiB).toFixed(a >= 10 * MiB ? 1 : 2)} MiB` }
  if (a >= KiB) { return `${(n / KiB).toFixed(a >= 10 * KiB ? 0 : 1)} KiB` }
  return `${n} B`
}

export function pct(x) {
  if (!Number.isFinite(x)) { return '--' }
  return `${(x * 100).toFixed(x >= 0.1 || x === 0 ? 0 : 1)}%`
}

const COUNT = new Intl.NumberFormat('en-US')
export const count = (n) => COUNT.format(n)

/** Microseconds, to three or four figures. */
export function time(us) {
  if (us == null || !Number.isFinite(us)) { return '--' }
  const a = Math.abs(us)
  const fix = (v) => v.toFixed(Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2)
  if (a === 0) { return '0' }
  if (a < 1) { return `${Math.round(us * 1000)} ns` }
  if (a < 1000) { return `${fix(us)} µs` }
  if (a < 1e6) { return `${fix(us / 1000)} ms` }
  return `${fix(us / 1e6)} s`
}

/** A point in time, with the decimals its ruler needs to tell ticks apart. */
export function tick(us, step) {
  const [unit, div] = step >= 1e6 ? ['s', 1e6] : step >= 1000 ? ['ms', 1000] : step >= 1 ? ['µs', 1] : ['ns', 0.001]
  return `${COUNT.format(Math.round(us / div))} ${unit}`
}
