/**
 * Request guard for every expensive or private API route.
 *
 * 1. A verified Firebase ID token is required. Anonymous Firebase sessions are
 *    allowed only where the route says so (the free preview).
 * 2. Rate limits per Firebase uid, per device hash and per IP.
 * 3. Cloudflare Turnstile where the route asks for it (fail closed in production).
 *
 * There is no shared client key: nothing in the browser bundle can unlock the API.
 */
import { verifyFirebaseIdToken, AuthUnavailableError } from './firebaseAuth.js'

const HOUR = 60 * 60 * 1000
export const LIMITS = {
  session: { uid: 6, device: 8, ip: 20 },
  upload: { uid: 10, device: 12, ip: 30 },
  extract: { uid: 6, device: 8, ip: 20 },
  generate: { uid: 8, device: 10, ip: 25 },
  bio: { uid: 10, device: 12, ip: 30 },
  read: { uid: 600, device: 600, ip: 1200 },
  default: { uid: 60, device: 80, ip: 150 },
}

const DEVICE_HASH = /^[a-f0-9]{64}$/

export function createRateStore() {
  const map = new Map()
  return {
    hit(key, max, windowMs = HOUR, now = Date.now()) {
      let entry = map.get(key)
      if (!entry || now - entry.start >= windowMs) { entry = { start: now, count: 0 }; map.set(key, entry) }
      entry.count += 1
      if (map.size > 50000) for (const [k, v] of map) { if (now - v.start >= windowMs) map.delete(k) }
      return entry.count > max ? { allowed: false, retryAfter: Math.ceil((entry.start + windowMs - now) / 1000) } : { allowed: true }
    },
  }
}
const sharedStore = createRateStore()

export function clientIp(request) {
  return request.headers.get('x-real-ip')
    || request.headers.get('x-forwarded-for')?.split(',')[0]?.trim()
    || 'unknown'
}

export function deviceHashOf(request) {
  const value = (request.headers.get('x-device-hash') || '').toLowerCase()
  return DEVICE_HASH.test(value) ? value : null
}

export async function verifyTurnstileToken(token, ip, { secret = process.env.TURNSTILE_SECRET_KEY, production = process.env.NODE_ENV === 'production', fetchImpl = fetch } = {}) {
  if (!secret) return production ? { ok: false, status: 503, error: 'Verification is unavailable' } : { ok: true, skipped: true }
  if (!token || typeof token !== 'string') return { ok: false, status: 403, error: 'Verification required' }
  try {
    const res = await fetchImpl('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams({ secret, response: token, remoteip: ip }),
    })
    const data = await res.json()
    return data.success === true ? { ok: true } : { ok: false, status: 403, error: 'Verification failed. Please try again.' }
  } catch {
    return { ok: false, status: 503, error: 'Verification is unavailable' }
  }
}

function deny(status, error, extra = {}) {
  return { ok: false, status, error, ...extra }
}

/**
 * @returns {Promise<{ok:true,user,ip,deviceHash}|{ok:false,status,error,retryAfter?}>}
 */
export async function guardRequest(request, {
  operation = 'default',
  allowAnonymous = true,
  turnstile = false,
  turnstileToken = null,
  deps = {},
} = {}) {
  const verify = deps.verifyIdToken || verifyFirebaseIdToken
  const store = deps.rateStore || sharedStore
  const checkTurnstile = deps.verifyTurnstile || verifyTurnstileToken

  const header = request.headers.get('authorization') || ''
  const token = header.startsWith('Bearer ') ? header.slice(7).trim() : ''
  if (!token) return deny(401, 'Sign-in required')

  let user
  try {
    user = await verify(token)
  } catch (error) {
    if (error instanceof AuthUnavailableError || error?.name === 'AuthUnavailableError') return deny(503, 'Sign-in is temporarily unavailable')
    return deny(401, 'Invalid sign-in')
  }
  if (!user?.uid) return deny(401, 'Invalid sign-in')
  if (user.isAnonymous && !allowAnonymous) return deny(403, 'An account is required for this action')

  const ip = clientIp(request)
  const deviceHash = deviceHashOf(request)
  const limits = LIMITS[operation] || LIMITS.default
  const checks = [[`${operation}:uid:${user.uid}`, limits.uid], [`${operation}:ip:${ip}`, limits.ip]]
  if (deviceHash) checks.push([`${operation}:dev:${deviceHash}`, limits.device])
  for (const [key, max] of checks) {
    const hit = store.hit(key, max)
    if (!hit.allowed) return deny(429, 'Too many requests. Please try again later.', { retryAfter: hit.retryAfter })
  }

  if (turnstile && user.isAnonymous) {
    const result = await checkTurnstile(turnstileToken || request.headers.get('x-turnstile-token'), ip)
    if (!result.ok) return deny(result.status || 403, result.error || 'Verification failed')
  }

  return { ok: true, user, ip, deviceHash }
}

export function denyResponse(guard) {
  const headers = guard.retryAfter ? { 'Retry-After': String(guard.retryAfter) } : undefined
  return Response.json({ error: guard.error }, { status: guard.status, headers })
}
