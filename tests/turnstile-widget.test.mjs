// Turnstile accepts only these sizes; any other value makes turnstile.render() throw and the free preview can never start.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'

test('Turnstile widget uses a size Cloudflare accepts and stays hidden unless a tap is needed', async () => {
  const src = await readFile(new URL('../components/Turnstile.jsx', import.meta.url), 'utf8')
  const size = src.match(/size:\s*'([a-z]+)'/)?.[1]
  assert.ok(['compact', 'flexible', 'normal'].includes(size), `size is "${size}"`)
  assert.match(src, /appearance:\s*'interaction-only'/)
})
