import { railwayAdmin } from '@/lib/railwayClient'
import { getDeviceId, buildDeviceCookie } from '@/lib/deviceTracking'
import { buildOwnershipCookie, createSessionOwnership } from '@/lib/sessionOwnership'
import { profileForFirebaseUser } from '@/lib/railwayIdentity'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { sanitizeShootProfile } from '@/lib/vibes'

/**
 * Starts a shoot. Needs a verified Firebase token (anonymous is fine) and, for
 * anonymous visitors, a Cloudflare Turnstile pass. Only the known values of
 * the 3-step flow are accepted; nothing free-text reaches a prompt.
 */
export async function POST(request) {
  let body
  try { body = await request.json() } catch { return Response.json({ error: 'Invalid request' }, { status: 400 }) }
  const guard = await guardRequest(request, { operation: 'session', turnstile: true, turnstileToken: body?.turnstileToken })
  if (!guard.ok) return denyResponse(guard)

  const shoot = sanitizeShootProfile(body?.shoot)
  if (!shoot) return Response.json({ error: 'Pick who we are shooting, an age and 3 vibes' }, { status: 400 })

  const { deviceId, isNew: isNewDevice } = getDeviceId(request)
  try {
    const db = railwayAdmin()
    const profile = await profileForFirebaseUser(guard.user)
    const ownership = createSessionOwnership()
    const { data, error } = await db.from('sessions').insert({
      user_id: profile.id,
      firebase_uid: guard.user.uid,
      physical_profile: null,
      personality_profile: shoot,
      photo_goal: shoot.photo_goal,
      status: 'pending',
      owner_token_hash: ownership.tokenHash,
      owner_expires_at: new Date(Date.now() + 30 * 86400000).toISOString(),
    }).select().single()
    if (error) throw new Error(error.message)

    const response = Response.json({ sessionId: data.id, pack: profile.pack || null, credits: profile.photo_credits || 0 })
    if (isNewDevice) response.headers.append('Set-Cookie', buildDeviceCookie(deviceId))
    response.headers.append('Set-Cookie', buildOwnershipCookie(data.id, ownership.token, 30 * 86400))
    return response
  } catch (err) {
    console.error('Session create error:', err?.message || 'unknown')
    return Response.json({ error: 'Failed to create session' }, { status: 500 })
  }
}
