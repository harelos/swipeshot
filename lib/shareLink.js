/**
 * "Email me my download link": a signed, read-only link to one session's
 * photos that works on any device (no ownership cookie needed) and dies with
 * the session (24 h free, 30 days paid).
 */
import { createHmac, timingSafeEqual } from 'crypto'

function secret() {
  const value = process.env.SESSION_OWNERSHIP_SECRET
  if (!value || value.length < 32) throw new Error('Share links are not configured')
  return value
}
const sign = (payload) => createHmac('sha256', secret()).update(`share:${payload}`).digest('base64url')

export function createShareToken(sessionId, expiresAt) {
  const payload = `${sessionId}.${Math.floor(new Date(expiresAt).getTime() / 1000)}`
  return `${Buffer.from(payload).toString('base64url')}.${sign(payload)}`
}

export function verifyShareToken(token, now = Date.now()) {
  const [encoded, supplied] = String(token || '').split('.')
  if (!encoded || !supplied) return null
  let payload
  try { payload = Buffer.from(encoded, 'base64url').toString('utf8') } catch { return null }
  const expected = Buffer.from(sign(payload))
  const given = Buffer.from(supplied)
  if (expected.length !== given.length || !timingSafeEqual(expected, given)) return null
  const [sessionId, exp] = payload.split('.')
  if (!sessionId || !(Number(exp) * 1000 > now)) return null
  return { sessionId }
}
