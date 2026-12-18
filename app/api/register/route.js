import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/
const uuidRegex = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

export async function POST(request) {
  try {
    const { email, sessionId } = await request.json()
    const normalizedEmail = typeof email === 'string' ? email.trim().toLowerCase() : ''

    if (!normalizedEmail || !sessionId) {
      return Response.json({ error: 'Email and session are required' }, { status: 400 })
    }
    if (!emailRegex.test(normalizedEmail)) {
      return Response.json({ error: 'Invalid email format' }, { status: 400 })
    }
    if (typeof sessionId !== 'string' || !uuidRegex.test(sessionId)) {
      return Response.json({ error: 'Invalid session' }, { status: 400 })
    }
    const sb = railwayAdmin()
    const ownership = await requireSessionOwnership(request, sb, sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })

    // This RPC locks the anonymous session, upserts its canonical email profile,
    // and links the session in one database transaction.
    const { data, error } = await sb.rpc('register_email_identity', {
      p_email: normalizedEmail,
      p_session_id: sessionId,
      p_anonymous_user_id: ownership.session.user_id,
    })

    if (error) {
      const status = error.code === 'P0002' ? 404 : error.code === 'P0001' ? 409 : error.code === '22023' ? 400 : 500
      console.error('Email registration failed:', error.code || 'unknown')
      return Response.json({ error: status === 500 ? 'Unable to save email. Please retry.' : 'Unable to link this session.' }, { status })
    }

    const identity = Array.isArray(data) ? data[0] : data
    if (!identity?.profile_id) {
      console.error('Email registration returned no profile id')
      return Response.json({ error: 'Unable to save email. Please retry.' }, { status: 500 })
    }

    return Response.json({
      userId: identity.profile_id,
      email: normalizedEmail,
      existing: Boolean(identity.existing),
    })
  } catch (err) {
    console.error('Email registration error:', err?.name || 'unknown')
    return Response.json({ error: 'Registration failed' }, { status: 500 })
  }
}
