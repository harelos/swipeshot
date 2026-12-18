import assert from 'node:assert/strict'

const { evaluateSafeSearch, moderateImage } = await import('../lib/imageModeration.js')

assert.equal(evaluateSafeSearch({ adult: 'UNLIKELY', violence: 'VERY_UNLIKELY', racy: 'POSSIBLE' }).allowed, true)
assert.equal(evaluateSafeSearch({ adult: 'LIKELY', violence: 'UNLIKELY', racy: 'UNLIKELY' }).allowed, false)
assert.equal(evaluateSafeSearch(null).allowed, false)

const originalMode = process.env.MODERATION_MODE
const originalEnv = process.env.NODE_ENV
process.env.NODE_ENV = 'development'
process.env.MODERATION_MODE = 'mock'
assert.deepEqual(await moderateImage(Buffer.from([1])), { allowed: true, provider: 'mock' })
process.env.MODERATION_MODE = originalMode
process.env.NODE_ENV = originalEnv

console.log('IMAGE MODERATION TESTS OK')
