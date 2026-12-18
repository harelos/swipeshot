import { railwayAdmin } from '@/lib/railwayClient'
import { firebaseIdentityFromRequest, profileForFirebaseUser } from '@/lib/railwayIdentity'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

export async function POST(request) {
  try {
    const { sessionId } = await request.json()
    const identity = await firebaseIdentityFromRequest(request)
    if (!identity) return Response.json({ error: 'Valid Firebase authentication is required' }, { status: 401 })
    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const profile = await profileForFirebaseUser(identity)
    const update = await db.from('sessions').update({ user_id: profile.id, firebase_uid: identity.uid }).eq('id', sessionId)
    if (update.error) throw new Error('Session link failed')
    return Response.json({ userId: profile.id, firebaseUid: identity.uid })
  } catch {
    return Response.json({ error: 'Could not link account' }, { status: 500 })
  }
}
