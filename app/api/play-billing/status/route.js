import { railwayAdmin } from '@/lib/railwayClient'
import { profileForSession } from '@/lib/playEntitlements'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { addonEligible } from '@/lib/packs'

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

export async function GET(request) {
  const guard = await guardRequest(request, { operation: 'read' })
  if (!guard.ok) return denyResponse(guard)
  const sessionId = new URL(request.url).searchParams.get('sessionId')
  if (!sessionId || !UUID.test(sessionId)) return Response.json({ error: 'Invalid session' }, { status: 400 })
  try {
    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at', guard.user)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const record = await profileForSession(db, sessionId)
    if (!record?.profile) return Response.json({ pack: null, credits: 0, isPaid: false, status: 'free' })
    return Response.json({
      pack: record.profile.pack || null,
      credits: record.profile.photo_credits || 0,
      addons: record.profile.addons || [],
      regenUntil: record.profile.regen_until || null,
      isPaid: Boolean(record.profile.pack),
      addonEligible: addonEligible(record.profile),
      status: record.profile.entitlement_status || 'free',
    })
  } catch {
    return Response.json({ error: 'Unable to read purchase status' }, { status: 500 })
  }
}
