import { supabaseAdmin } from '@/lib/supabase'
import { verifyApiRequest } from '@/lib/apiAuth'

export async function POST(request) {
  const auth = verifyApiRequest(request)
  if (!auth.ok) return Response.json({ error: auth.error }, { status: auth.status })

  try {
    const { userId, sessionId, photos } = await request.json()
    if (!userId || !sessionId) return Response.json({ error: 'Missing params' }, { status: 400 })

    // Bug 3.3 fix: sanitize path components to prevent traversal
    const safeUserId = userId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)
    const safeSessionId = sessionId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)

    const sb = supabaseAdmin()
    const saved = []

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

      const path = `${safeUserId}/${safeSessionId}/ref-${i}.jpg`
      const { error } = await sb.storage
        .from('reference-photos')
        .upload(path, buf, { contentType: mimeType, upsert: true })

      if (error) { console.error('Upload error:', error); continue }

      await sb.from('reference_photos').insert({
        session_id: sessionId,
        user_id: userId,
        storage_path: path,
      })
      saved.push(path)
    }

    return Response.json({ saved, count: saved.length })
  } catch (err) {
    console.error('Upload route error:', err)
    return Response.json({ error: 'Upload failed' }, { status: 500 })
  }
}
