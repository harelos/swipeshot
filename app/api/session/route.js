import { railwayAdmin } from '@/lib/railwayClient'
import { verifyApiRequest } from '@/lib/apiAuth'
import { getDeviceId, buildDeviceCookie } from '@/lib/deviceTracking'
import { buildOwnershipCookie, createSessionOwnership } from '@/lib/sessionOwnership'
import { randomUUID } from 'crypto'
import { firebaseIdentityFromRequest, profileForFirebaseUser } from '@/lib/railwayIdentity'

export async function POST(request) {
  // Bug 1.4 fix: verify request came from our app
  const auth = verifyApiRequest(request)
  if (!auth.ok) {
    return Response.json({ error: auth.error }, { status: auth.status })
  }

  // Set device cookie early so it exists before /api/generate
  const { deviceId, isNew: isNewDevice } = getDeviceId(request)

  try {
    const { physicalProfile, personalityProfile } = await request.json()

    const sb = railwayAdmin()
    const ownership = createSessionOwnership()
    // Anonymous identity is minted on the server. A client-provided userId must
    // never be able to select another user's paid profile or session.
    const identity = await firebaseIdentityFromRequest(request)
    const profile = identity ? await profileForFirebaseUser(identity) : null
    const userId = profile?.id || `anon_${randomUUID()}`
    const ownerExpiresAt = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString()

    const { data, error } = await sb.from('sessions').insert({
      user_id: userId,
      firebase_uid: identity?.uid || null,
      physical_profile: physicalProfile,
      personality_profile: personalityProfile,
      photo_goal: personalityProfile?.photo_goal || 'expressive_authentic',
      status: 'pending',
      owner_token_hash: ownership.tokenHash,
      owner_expires_at: ownerExpiresAt,
    }).select().single()

    if (error) throw error

    const response = Response.json({ sessionId: data.id, userId })
    if (isNewDevice) response.headers.append('Set-Cookie', buildDeviceCookie(deviceId))
    response.headers.append('Set-Cookie', buildOwnershipCookie(data.id, ownership.token))
    return response
  } catch (err) {
    console.error('Session create error:', err)
    return Response.json({ error: 'Failed to create session' }, { status: 500 })
  }
}
