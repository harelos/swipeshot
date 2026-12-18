import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'

export async function POST(request) {
  const guard = await guardRequest(request, { operation: 'default' })
  if (!guard.ok) return denyResponse(guard)
  try {
    const { sessionId, contentType, contentId, reason } = await request.json()
    if (!sessionId || contentType !== 'photo' || !contentId) return Response.json({ error: 'Invalid report' }, { status: 400 })
    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at', guard.user)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const { data: photo, error: photoError } = await db.from('generated_photos').select('id').eq('id', contentId).eq('session_id', sessionId).maybeSingle()
    if (photoError || !photo) return Response.json({ error: 'Photo not found' }, { status: 404 })
    await db.from('reports').insert({ reporter_user_id: ownership.session.user_id, content_type: contentType, content_id: contentId, reason: String(reason || 'No reason provided').slice(0, 500) })
    return Response.json({ success: true })
  } catch (err) {
    console.error('Report error:', err?.name || 'unknown')
    return Response.json({ error: 'Report failed' }, { status: 500 })
  }
}
