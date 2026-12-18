import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { verifyShareToken } from '@/lib/shareLink'
import { variantFor } from '@/lib/assetVariants'

export const dynamic = 'force-dynamic'

/**
 * Photos for one session. Each photo gets the variant this viewer may see:
 * clean only after a pack is bought; otherwise the free one is watermarked and
 * the rest are a tiny blurred copy. Storage paths and provider URLs are never
 * returned.
 */
export async function GET(request) {
  try {
    const params = new URL(request.url).searchParams
    const link = params.get('link')
    const db = railwayAdmin()
    let sessionId = params.get('sessionId')

    if (link) {
      const shared = verifyShareToken(link)
      if (!shared) return Response.json({ error: 'This link has expired' }, { status: 410 })
      sessionId = shared.sessionId
    } else {
      const guard = await guardRequest(request, { operation: 'read' })
      if (!guard.ok) return denyResponse(guard)
      if (!sessionId) return Response.json({ error: 'Missing sessionId' }, { status: 400 })
      const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at', guard.user)
      if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    }

    const { data: session } = await db.from('sessions').select('id, user_id, pack, generation_status, generation_target, expires_at').eq('id', sessionId).maybeSingle()
    if (!session) return Response.json({ error: 'Session not found' }, { status: 404 })
    const { data: profile } = await db.from('profiles').select('pack').eq('id', session.user_id).maybeSingle()
    const paid = Boolean(session.pack || profile?.pack)

    const { data: photos, error } = await db.from('generated_photos').select('id, storage_path, is_locked, is_preview, preview_rank, vibe, revision_of, created_at').eq('session_id', sessionId).order('created_at', { ascending: true })
    if (error) throw error

    const ordered = [...(photos || [])].sort((a, b) => {
      const ra = a.is_preview ? (a.preview_rank || 99) : 100
      const rb = b.is_preview ? (b.preview_rank || 99) : 100
      return ra - rb || String(a.created_at).localeCompare(String(b.created_at))
    })
    const out = []
    for (const photo of ordered) {
      if (!photo.storage_path || photo.storage_path === 'pending') continue
      if (photo.is_preview && !photo.preview_rank) continue
      const variant = variantFor(photo, { paid })
      const { data: signed } = await db.storage.from('generated-photos').createSignedUrl(photo.storage_path, 3600, variant)
      if (!signed?.signedUrl) continue
      out.push({
        id: photo.id,
        url: signed.signedUrl,
        locked: variant === 'blur',
        watermarked: variant === 'wm',
        vibe: photo.vibe || null,
        isPreview: Boolean(photo.is_preview),
        revisionOf: photo.revision_of || null,
      })
    }

    return Response.json({
      photos: out,
      paid,
      pack: session.pack || profile?.pack || null,
      status: session.generation_status || null,
      target: session.generation_target || 0,
      expiresAt: session.expires_at,
      readOnly: Boolean(link),
    })
  } catch (err) {
    console.error('Photos fetch error:', err?.message || 'unknown')
    return Response.json({ error: 'Failed to fetch photos' }, { status: 500 })
  }
}
