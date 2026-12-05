import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'
import { test } from 'node:test'

import { SAMPLES } from '../src/samples.js'
import stats from '../src/samples.stats.json' with { type: 'json' }
import { sampleStats } from '../scripts/sample_stats.mjs'

test('every example file is an example, and every example\'s files are there', () => {
  const files = readdirSync(new URL('../public/samples', import.meta.url)).sort()
  assert.deepEqual(SAMPLES.flatMap((s) => s.files).sort(), files)
})

test('the numbers on the example cards are those of the files (npm run samples)', async () => {
  assert.deepEqual(await sampleStats(SAMPLES), stats)
})
