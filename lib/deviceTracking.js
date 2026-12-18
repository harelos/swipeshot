/**
 * Free preview gate.
 *
 * One free preview (4 photos: 1 shown, 3 blurred) per person. "Person" is
 * matched on any of: the Firebase uid, the HttpOnly device cookie, or the
 * device hash on the same IP. One IP gets at most 3 free previews a day
 * (shared homes, offices). Free generation costs real money, so every
 * failure here fails CLOSED.
 */
import { randomUUID } from 'crypto'

const COOKIE_NAME = '__profilemuse_did'
const COOKIE_MAX_AGE = 365 * 24 * 60 * 60
const DEVICE_ID = /^[0-9a-f-]{36}$/i
export const FREE_PREVIEWS_PER_PERSON = 1
export const FREE_PREVIEWS_PER_IP_PER_DAY = 3

export function getDeviceId(request) {
  const cookieHeader = request.headers.get('cookie') || ''
  const match = cookieHeader.match(new RegExp(`(?:^|;\\s*)${COOKIE_NAME}=([^;]+)`))
  if (match && DEVICE_ID.test(match[1])) return { deviceId: match[1], isNew: false }
  return { deviceId: randomUUID(), isNew: true }
}

export function buildDeviceCookie(deviceId) {
  return `${COOKIE_NAME}=${deviceId}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${COOKIE_MAX_AGE}`
}

const today = (now = new Date()) => now.toISOString().slice(0, 10)

/**
 * @returns {Promise<{allowed:boolean, code?:string, reason?:string}>}
 */
export async function checkFreeTrial({ uid, deviceId, deviceHash, ip }, db, now = new Date()) {
  try {
    const used = async (query) => {
      const { data, error } = await query
      if (error) throw new Error(error.message)
      return (Array.isArray(data) ? data : data ? [data] : []).some((row) => (row.total_generations || 0) >= FREE_PREVIEWS_PER_PERSON || row.blocked)
    }
    const cols = 'total_generations, blocked'
    if (uid && await used(db.from('device_limits').select(cols).eq('firebase_uid', uid))) return deny()
    if (deviceId && await used(db.from('device_limits').select(cols).eq('device_id', deviceId))) return deny()
    if (deviceHash && ip && await used(db.from('device_limits').select(cols).eq('device_hash', deviceHash).eq('ip_address', ip))) return deny()
    if (ip) {
      const { data, error } = await db.from('device_limits').select('free_generations_today').eq('ip_address', ip).eq('last_generation_date', today(now))
      if (error) throw new Error(error.message)
      const fromIp = (data || []).reduce((sum, row) => sum + (row.free_generations_today || 0), 0)
      if (fromIp >= FREE_PREVIEWS_PER_IP_PER_DAY) return { allowed: false, code: 'IP_LIMITED', reason: 'Free previews from this network are used up for today.' }
    }
    return { allowed: true }
  } catch (error) {
    console.error('[FreeTrial] check unavailable:', error.message)
    return { allowed: false, code: 'TRIAL_CHECK_UNAVAILABLE', reason: 'We could not start your free preview. Please try again in a minute.' }
  }
}

function deny() {
  return { allowed: false, code: 'FREE_PREVIEW_USED', reason: 'Your free preview is already ready. Unlock a pack to create more photos.' }
}

export async function recordFreeTrial({ uid, deviceId, deviceHash, ip }, db, now = new Date()) {
  const { error } = await db.from('device_limits').upsert({
    device_id: deviceId,
    device_hash: deviceHash || null,
    firebase_uid: uid || null,
    ip_address: ip || null,
    free_generations_today: 1,
    total_generations: 1,
    last_generation_date: today(now),
  }, { onConflict: 'device_id' })
  if (error) throw new Error(`Free preview could not be recorded: ${error.message}`)
}

/** Bots go from session to generate in a few seconds; people take longer. */
export function checkSessionTiming(sessionCreatedAt, now = Date.now()) {
  if (!sessionCreatedAt || process.env.NODE_ENV === 'development') return { ok: true }
  return (now - new Date(sessionCreatedAt).getTime()) / 1000 < 3
    ? { ok: false, reason: 'Request too fast. Please try again.' }
    : { ok: true }
}
