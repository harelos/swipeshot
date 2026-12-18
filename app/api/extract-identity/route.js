import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { extractPhysicalProfile } from '@/lib/identityExtract'
import { getPrivateObject } from '@/lib/privateStorage'

/**
 * Reads the first stored (already moderated) selfie of the caller's own
 * session. It no longer accepts raw images, so it cannot be used as a free
 * proxy to the vision model.
 */
export async function POST(request) {
  const guard = await guardRequest(request, { operation: 'extract' })
  if (!guard.ok) return denyResponse(guard)
  try {
    const { sessionId } = await request.json()
    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at, physical_profile', guard.user)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    if (ownership.session.physical_profile) return Response.json({ ok: true, cached: true })
    const { data: refs } = await db.from('reference_photos').select('storage_path').eq('session_id', sessionId)
    if (!refs?.length) return Response.json({ error: 'Upload your selfies first' }, { status: 409 })
    const buffer = await getPrivateObject('reference-photos', refs[0].storage_path)
    const physical = await extractPhysicalProfile(buffer)
    if (!physical) return Response.json({ error: 'Extraction failed' }, { status: 502 })
    await db.from('sessions').update({ physical_profile: physical }).eq('id', sessionId)
    return Response.json({ ok: true })
  } catch (err) {
    console.error('Identity extraction error:', err?.message || 'unknown')
    return Response.json({ error: 'Extraction failed' }, { status: 500 })
  }
}
