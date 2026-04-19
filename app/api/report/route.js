import { supabaseAdmin } from '@/lib/supabase'

export async function POST(request) {
  try {
    const { reporterUserId, contentType, contentId, reason } = await request.json()
    const sb = supabaseAdmin()

    await sb.from('reports').insert({
      reporter_user_id: reporterUserId,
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
