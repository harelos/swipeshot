import { railwayAdmin } from '@/lib/railwayClient'
import { profileForFirebaseUser } from '@/lib/railwayIdentity'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

export async function POST(request) {
  try {
    const guard = await guardRequest(request, { operation: 'default', allowAnonymous: false })
    if (!guard.ok) return denyResponse(guard)
    const identity = guard.user
    const { sessionId } = await request.json()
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
