import { railwayAdmin } from '@/lib/railwayClient'
import { verifyApiRequest } from '@/lib/apiAuth'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { moderateImage } from '@/lib/imageModeration'

export async function POST(request) {
  const auth = verifyApiRequest(request)
  if (!auth.ok) return Response.json({ error: auth.error }, { status: auth.status })

  try {
    const { sessionId, photos } = await request.json()
    if (!sessionId || !Array.isArray(photos)) return Response.json({ error: 'Missing params' }, { status: 400 })

    const sb = railwayAdmin()
    const ownership = await requireSessionOwnership(request, sb, sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const userId = ownership.session.user_id

    // Bug 3.3 fix: sanitize path components to prevent traversal
    const safeUserId = userId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)
    const safeSessionId = sessionId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)

    const saved = []
    let moderationUnavailable = false

    for (let i = 0; i < Math.min(photos.length, 6); i++) {
      const { base64, mimeType = 'image/jpeg' } = photos[i]
      if (!base64) continue

      // Validate it's actually an image (check base64 header bytes)
      const header = Buffer.from(base64.slice(0, 8), 'base64')
      const isJpeg = header[0] === 0xFF && header[1] === 0xD8
      const isPng = header[0] === 0x89 && header[1] === 0x50
      if (!isJpeg && !isPng) {
        console.warn(`Photo ${i} failed image validation — skipping`)
        continue
      }

      const buf = Buffer.from(base64, 'base64')
      if (buf.length > 10 * 1024 * 1024) { // 10MB limit
        console.warn(`Photo ${i} too large — skipping`)
        continue
      }

      const moderation = await moderateImage(buf)
      if (!moderation.allowed) {
        moderationUnavailable ||= Boolean(moderation.unavailable)
        console.warn(`Photo ${i} rejected before storage: ${moderation.reason}`)
        continue
      }

      const path = `${safeUserId}/${safeSessionId}/ref-${i}.jpg`
      const { error } = await sb.storage
        .from('reference-photos')
        .upload(path, buf, { contentType: mimeType, upsert: true })

      if (error) { console.error('Upload error:', error); continue }

      const { error: recordError } = await sb.from('reference_photos').insert({
        session_id: sessionId,
        user_id: userId,
        storage_path: path,
      })
      if (recordError) {
        await sb.storage.from('reference-photos').remove([path])
        console.error('Reference photo record error:', recordError.message)
        continue
      }
      saved.push(path)
    }

    if (!saved.length) {
      return Response.json({ error: moderationUnavailable ? 'Image moderation is temporarily unavailable. Please try again.' : 'No safe photos could be uploaded.' }, { status: moderationUnavailable ? 503 : 422 })
    }
    return Response.json({ saved, count: saved.length })
  } catch (err) {
    console.error('Upload route error:', err)
    return Response.json({ error: 'Upload failed' }, { status: 500 })
  }
}
