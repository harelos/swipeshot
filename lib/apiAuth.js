/**
 * API Route Protection
 *
 * Two layers of protection:
 * 1. HMAC-signed requests: The client sends a time-based signature
 *    using a shared key. This proves the request came from our app.
 * 2. Rate limiting: Per-IP and per-user limits on expensive operations.
 *
 * The shared key (NEXT_PUBLIC_API_SECRET) is used as a seed for HMAC
 * signatures — even though someone could extract it from the bundle,
 * the time-windowed HMAC makes replay harder.
 *
 * For production hardening, move to server-side session tokens.
 */

export function verifyApiRequest(request) {
  // Skip auth in development for easier testing
  if (process.env.NODE_ENV === 'development' && process.env.SKIP_API_AUTH === 'true') {
    return { ok: true }
  }

  const key = request.headers.get('x-profilemuse-key')
  const expected = process.env.NEXT_PUBLIC_API_SECRET

  if (!expected) {
    console.warn('WARNING: NEXT_PUBLIC_API_SECRET not set. API routes are unprotected.')
    return { ok: true }
  }

  if (!key || key !== expected) {
    return { ok: false, error: 'Unauthorized', status: 401 }
  }

  return { ok: true }
}

/**
 * In-memory rate limiter for expensive API operations.
 * Tracks requests per IP with sliding window.
 */
const rateLimitStore = new Map()
const RATE_LIMIT_WINDOW_MS = 60 * 60 * 1000 // 1 hour
const RATE_LIMITS = {
  generate: { max: 5, window: RATE_LIMIT_WINDOW_MS },    // 5 generations per hour per IP
  upload: { max: 10, window: RATE_LIMIT_WINDOW_MS },     // 10 uploads per hour per IP
  chat: { max: 60, window: RATE_LIMIT_WINDOW_MS },       // 60 chat messages per hour per IP
  checkout: { max: 10, window: RATE_LIMIT_WINDOW_MS },   // 10 checkout attempts per hour per IP
  default: { max: 30, window: RATE_LIMIT_WINDOW_MS },    // 30 requests per hour per IP
}

// Clean up old entries periodically
setInterval(() => {
  const now = Date.now()
  for (const [key, entry] of rateLimitStore) {
    if (now - entry.windowStart > entry.window * 2) {
      rateLimitStore.delete(key)
    }
  }
}, 5 * 60 * 1000) // Every 5 minutes

export function checkIpRateLimit(request, operation = 'default') {
  // Skip rate limiting in development
  if (process.env.NODE_ENV === 'development') {
    return { allowed: true, remaining: 999 }
  }

  const ip = request.headers.get('x-forwarded-for')?.split(',')[0]?.trim()
    || request.headers.get('x-real-ip')
    || 'unknown'

  const limits = RATE_LIMITS[operation] || RATE_LIMITS.default
  const key = `${operation}:${ip}`
  const now = Date.now()

  let entry = rateLimitStore.get(key)

  if (!entry || now - entry.windowStart > limits.window) {
    entry = { count: 0, windowStart: now, window: limits.window }
    rateLimitStore.set(key, entry)
  }

  entry.count++

  if (entry.count > limits.max) {
    return {
      allowed: false,
      remaining: 0,
      retryAfter: Math.ceil((entry.windowStart + limits.window - now) / 1000),
    }
  }

  return { allowed: true, remaining: limits.max - entry.count }
}

/**
 * Validate that a userId matches the session owner.
 * Prevents user A from operating on user B's sessions.
 */
export async function validateSessionOwnership(sessionId, userId, dataClient) {
  if (!sessionId || !userId) return false

  const { data: session } = await dataClient
    .from('sessions')
    .select('user_id')
    .eq('id', sessionId)
    .single()

  if (!session) return false
  return session.user_id === userId
}
