import { createHmac, randomBytes, timingSafeEqual } from 'crypto'

const COOKIE_PREFIX = '__profilemuse_owner_'
const DEFAULT_SESSION_TTL_SECONDS = 24 * 60 * 60

function ownershipSecret() {
  const secret = process.env.SESSION_OWNERSHIP_SECRET
  if (!secret || secret.length < 32) {
    throw new Error('Session ownership is not configured')
  }
  return secret
}

export function ownerCookieName(sessionId) {
  return `${COOKIE_PREFIX}${sessionId}`
}

export function hashOwnershipToken(token) {
  return createHmac('sha256', ownershipSecret()).update(token).digest('hex')
}

export function createSessionOwnership() {
  const token = randomBytes(32).toString('base64url')
  return { token, tokenHash: hashOwnershipToken(token) }
}

export function buildOwnershipCookie(sessionId, token, maxAge = DEFAULT_SESSION_TTL_SECONDS) {
  const secure = process.env.NODE_ENV === 'production' ? '; Secure' : ''
  return `${ownerCookieName(sessionId)}=${token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAge}${secure}`
}

function requestCookie(request, name) {
  const cookieHeader = request.headers.get('cookie') || ''
  const match = cookieHeader.match(new RegExp(`(?:^|;\\s*)${name}=([^;]+)`))
  return match ? match[1] : null
}

function hashesMatch(expected, actual) {
  if (!expected || !actual) return false
  const expectedBuffer = Buffer.from(expected, 'utf8')
  const actualBuffer = Buffer.from(actual, 'utf8')
  return expectedBuffer.length === actualBuffer.length && timingSafeEqual(expectedBuffer, actualBuffer)
}

async function verifiedAuthUser(request, dataClient) {
  const authorization = request.headers.get('authorization') || ''
  if (!authorization.startsWith('Bearer ') || !dataClient.auth?.getUser) return null
  const { data, error } = await dataClient.auth.getUser(authorization.slice(7))
  return error ? null : data?.user || null
}

/**
 * Proves that this request owns a session. Anonymous sessions use an HttpOnly
 * random cookie; Firebase-authenticated users can use a verified bearer token.
 */
export async function requireSessionOwnership(request, dataClient, sessionId, select = 'id, user_id, firebase_uid, owner_token_hash, owner_expires_at, physical_profile, personality_profile, created_at, pack', verifiedUser = undefined) {
  if (!sessionId || typeof sessionId !== 'string') {
    return { ok: false, status: 400, error: 'Invalid session' }
  }

  let result
  try {
    const selectedColumns = String(select).split(',').map((column) => column.trim())
    const effectiveSelect = select === '*' || selectedColumns.includes('firebase_uid')
      ? select
      : `${select}, firebase_uid`
    result = await dataClient.from('sessions').select(effectiveSelect).eq('id', sessionId).maybeSingle()
  } catch {
    return { ok: false, status: 503, error: 'Session ownership is unavailable' }
  }
  if (result.error) {
    const unavailable = /owner_token_hash|owner_expires_at|schema cache/i.test(result.error.message || '')
    return { ok: false, status: unavailable ? 503 : 500, error: unavailable ? 'Session ownership is not configured' : 'Session lookup failed' }
  }
  const session = result.data
  if (!session) return { ok: false, status: 404, error: 'Session not found' }

  const authUser = verifiedUser !== undefined ? verifiedUser : await verifiedAuthUser(request, dataClient)
  if (authUser?.uid && authUser.uid === session.firebase_uid) return { ok: true, session, method: 'firebase_auth' }

  if (session.owner_expires_at && new Date(session.owner_expires_at).getTime() <= Date.now()) {
    return { ok: false, status: 401, error: 'Session access has expired' }
  }

  const token = requestCookie(request, ownerCookieName(sessionId))
  if (!token) return { ok: false, status: 401, error: 'Session ownership proof is required' }

  try {
    if (!hashesMatch(session.owner_token_hash, hashOwnershipToken(token))) {
      return { ok: false, status: 403, error: 'You do not own this session' }
    }
  } catch {
    return { ok: false, status: 503, error: 'Session ownership is not configured' }
  }
  return { ok: true, session, method: 'cookie' }
}
