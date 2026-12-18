import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

export async function POST(request) {
  try {
    const { sessionId, contentType, contentId, reason } = await request.json()
    if (!sessionId || contentType !== 'photo' || !contentId) return Response.json({ error: 'Invalid report' }, { status: 400 })
    const sb = railwayAdmin()
    const ownership = await requireSessionOwnership(request, sb, sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const { data: photo, error: photoError } = await sb.from('generated_photos').select('id').eq('id', contentId).eq('session_id', sessionId).maybeSingle()
    if (photoError || !photo) return Response.json({ error: 'Photo not found' }, { status: 404 })

    await sb.from('reports').insert({
      reporter_user_id: ownership.session.user_id,
      content_type: contentType,
      content_id: contentId,
      reason: reason || 'No reason provided',
    })

    return Response.json({ success: true })
  } catch (err) {
    console.error('Report error:', err)
    return Response.json({ error: 'Report failed' }, { status: 500 })
  }
}
