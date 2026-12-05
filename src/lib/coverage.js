// Where each record of a trace file turns up. The readers tally everything
// they pass, so a new sort of record shows up here as "not shown" rather than
// going missing, and tests/accuracy.test.mjs fails until it is given a place.

import { GROUP_OF, K, KIND_LABEL, kindOf } from './kinds.js'
import { LAYERS, LAYER_OF } from './layout.js'

const PLACES = {
  fwdbwd: 'the line from a forward op to its backward',
  ac2g: 'the line from GPU work to its launch',
  'graph dependencies': 'Runs after and Runs before, when a graph’s kernel is selected',
  'names and sort order': 'thread names',
  'counter samples': 'Timeline: Counters',
  moments: 'Summary: recording',
  Trace: 'Summary: recording',
}

/** @returns {{what: string, n: number, where: string|null}[]} most first */
export function coverage(m) {
  return m.tally.map(([what, n]) => ({ what, n, where: PLACES[what] ?? eventPlace(what) })).sort((a, b) => b.n - a.n)
}

function eventPlace(what) {
  const label = KIND_LABEL.indexOf(what) // .pftrace records are tallied by kind, JSON ones by category
  if (/^"/.test(what)) { return null }
  const layer = LAYER_OF[GROUP_OF[label >= 0 ? label : kindOf(what)]]
  const name = LAYERS.find(([key]) => key === layer)?.[1] ?? 'GPU'
  return `Timeline: ${kindOf(what) === K.python || label === K.python ? 'Python and Modules' : name}`
}
