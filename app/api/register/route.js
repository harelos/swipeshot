import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { mailConfigured, sendDownloadLink } from '@/lib/mailer'
import { createShareToken } from '@/lib/shareLink'

const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/

/** Optional: "Email me my download link". Never required to see or buy photos. */
export async function POST(request) {
  const guard = await guardRequest(request, { operation: 'default' })
  if (!guard.ok) return denyResponse(guard)
  try {
    const { email, sessionId } = await request.json()
    const normalized = typeof email === 'string' ? email.trim().toLowerCase().slice(0, 254) : ''
    if (!emailRegex.test(normalized)) return Response.json({ error: 'Check the email address' }, { status: 400 })
    if (!mailConfigured()) return Response.json({ error: 'Email links are not available right now' }, { status: 503 })

    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at', guard.user)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const { data: session } = await db.from('sessions').select('id, expires_at').eq('id', sessionId).maybeSingle()
    if (!session) return Response.json({ error: 'Session not found' }, { status: 404 })

    const { data: profile } = await db.from('profiles').select('email').eq('id', ownership.session.user_id).maybeSingle()
    if (profile && !profile.email) {
      const taken = await db.from('profiles').select('id').eq('email', normalized).maybeSingle()
      if (!taken.data) await db.from('profiles').update({ email: normalized }).eq('id', ownership.session.user_id)
    }
    const base = process.env.NEXT_PUBLIC_APP_URL || new URL(request.url).origin
    const link = `${base}/results?link=${encodeURIComponent(createShareToken(sessionId, session.expires_at))}`
    const result = await sendDownloadLink({ to: normalized, link, expiresAt: session.expires_at })
    await db.from('email_requests').insert({ session_id: sessionId, email: normalized, status: result.sent ? 'sent' : `failed:${result.reason}` })
    if (!result.sent) return Response.json({ error: 'We could not send the email. Please try again.' }, { status: 502 })
    return Response.json({ sent: true })
  } catch (err) {
    console.error('Email link error:', err?.name || 'unknown')
    return Response.json({ error: 'We could not send the email. Please try again.' }, { status: 500 })
  }
}
