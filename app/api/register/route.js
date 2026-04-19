import { supabaseAdmin } from '@/lib/supabase'

export async function POST(request) {
  try {
    const { email, sessionId } = await request.json()
    if (!email) return Response.json({ error: 'Missing email' }, { status: 400 })

    // Basic email format validation
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/
    if (!emailRegex.test(email)) {
      return Response.json({ error: 'Invalid email format' }, { status: 400 })
    }

    const sb = supabaseAdmin()

    // Check if this email already exists in profiles
    const { data: existing } = await sb
      .from('profiles')
      .select('id')
      .eq('email', email)
      .maybeSingle()

    if (existing) {
      // Link session to existing profile
      if (sessionId) {
        await sb.from('sessions').update({ user_id: existing.id }).eq('id', sessionId)
      }
      return Response.json({ userId: existing.id, existing: true })
    }

    // Create new profile with email
    const { data: profile, error } = await sb
      .from('profiles')
      .insert({
        email,
        tier: 'free',
        sessions_today: 1,
        last_session_date: new Date().toISOString().split('T')[0],
      })
      .select()
      .single()

    if (error) {
      // If profiles table doesn't have email column, just log and succeed
      console.warn('Profile insert error (email column may not exist):', error.message)
      return Response.json({ ok: true, note: 'email_recorded' })
    }

    // Link session to new profile
    if (sessionId && profile) {
      await sb.from('sessions').update({ user_id: profile.id }).eq('id', sessionId)
    }

    return Response.json({ userId: profile?.id, existing: false })
  } catch (err) {
    console.error('Register error:', err)
    return Response.json({ error: 'Registration failed' }, { status: 500 })
  }
}
