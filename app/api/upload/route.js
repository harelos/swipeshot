import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { moderateImage } from '@/lib/imageModeration'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { SELFIE_TTL_HOURS } from '@/lib/cleanup'

const MAX_PHOTOS = 6
const MAX_BYTES = 6 * 1024 * 1024

export async function POST(request) {
  const guard = await guardRequest(request, { operation: 'upload' })
  if (!guard.ok) return denyResponse(guard)
  try {
    const { sessionId, photos } = await request.json()
    if (!sessionId || !Array.isArray(photos) || !photos.length) return Response.json({ error: 'Missing params' }, { status: 400 })

    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at', guard.user)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const userId = ownership.session.user_id
    const safeUserId = userId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64)
    const safeSessionId = sessionId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64)
    const expiresAt = new Date(Date.now() + SELFIE_TTL_HOURS * 3600 * 1000).toISOString()

    const saved = []
    let moderationUnavailable = false
    for (let i = 0; i < Math.min(photos.length, MAX_PHOTOS); i++) {
      const base64 = typeof photos[i]?.base64 === 'string' ? photos[i].base64 : ''
      const buf = Buffer.from(base64, 'base64')
      const isJpeg = buf[0] === 0xFF && buf[1] === 0xD8
      const isPng = buf[0] === 0x89 && buf[1] === 0x50
      if ((!isJpeg && !isPng) || buf.length > MAX_BYTES) continue

      const moderation = await moderateImage(buf)
      if (!moderation.allowed) { moderationUnavailable ||= Boolean(moderation.unavailable); continue }

      const path = `${safeUserId}/${safeSessionId}/ref-${Date.now()}-${i}.${isPng ? 'png' : 'jpg'}`
      const { error } = await db.storage.from('reference-photos').upload(path, buf, { contentType: isPng ? 'image/png' : 'image/jpeg' })
      if (error) continue
      const { error: recordError } = await db.from('reference_photos').insert({ session_id: sessionId, user_id: userId, storage_path: path, expires_at: expiresAt })
      if (recordError) { await db.storage.from('reference-photos').remove([path]); continue }
      saved.push(path)
    }

    if (!saved.length) {
      return Response.json({ error: moderationUnavailable ? 'Photo checks are temporarily unavailable. Please try again.' : 'None of these photos could be used.' }, { status: moderationUnavailable ? 503 : 422 })
    }
    return Response.json({ count: saved.length, deletesAt: expiresAt })
  } catch (err) {
    console.error('Upload route error:', err?.message || 'unknown')
    return Response.json({ error: 'Upload failed' }, { status: 500 })
  }
}
