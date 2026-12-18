import { railwayAdmin } from '@/lib/railwayClient'
import { profileForSession } from '@/lib/playEntitlements'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

export async function GET(request) {
  const sessionId = new URL(request.url).searchParams.get('sessionId')
  if (!sessionId || !UUID.test(sessionId)) return Response.json({ error: 'Invalid session' }, { status: 400 })

  try {
    const sb = railwayAdmin()
    const ownership = await requireSessionOwnership(request, sb, sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const record = await profileForSession(sb, sessionId)
    if (!record) return Response.json({ error: 'Session not found' }, { status: 404 })
    if (!record.profile) return Response.json({ tier: 'free', isPaid: false, status: 'anonymous' })
    return Response.json({
      tier: record.profile.is_paid ? record.profile.tier : 'free',
      isPaid: Boolean(record.profile.is_paid),
      status: record.profile.entitlement_status || 'free',
    })
  } catch {
    return Response.json({ error: 'Unable to read purchase status' }, { status: 500 })
  }
}
