import { trackEvent } from '@/lib/analytics'
import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

export async function POST(request) {
  try {
    const { event, meta } = await request.json()
    if (!event || typeof event !== 'string') {
      return Response.json({ error: 'Missing event' }, { status: 400 })
    }

    let userId = null
    const sessionId = meta?.sessionId || null
    if (sessionId) {
      const ownership = await requireSessionOwnership(request, railwayAdmin(), sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
      if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
      userId = ownership.session.user_id
    }

    await trackEvent(event, {
      userId,
      sessionId,
      meta,
      request,
    })

    return Response.json({ ok: true })
  } catch (err) {
    // Always return 200 — analytics should never show errors to users
    return Response.json({ ok: true })
  }
}
