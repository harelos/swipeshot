import { supabaseAdmin } from '@/lib/supabase'
import { verifyApiRequest } from '@/lib/apiAuth'
import { getDeviceId, buildDeviceCookie } from '@/lib/deviceTracking'

export async function POST(request) {
  // Bug 1.4 fix: verify request came from our app
  const auth = verifyApiRequest(request)
  if (!auth.ok) {
    return Response.json({ error: auth.error }, { status: auth.status })
  }

  // Set device cookie early so it exists before /api/generate
  const { deviceId, isNew: isNewDevice } = getDeviceId(request)

  try {
    const { userId, physicalProfile, personalityProfile, isPremium } = await request.json()
    if (!userId) return Response.json({ error: 'Missing userId' }, { status: 400 })

    const sb = supabaseAdmin()

    const { data, error } = await sb.from('sessions').insert({
      user_id: userId,
      physical_profile: physicalProfile,
      personality_profile: personalityProfile,
      photo_goal: personalityProfile?.photo_goal || 'expressive_authentic',
      status: 'pending',
    }).select().single()

    if (error) throw error

    const responseHeaders = {}
    if (isNewDevice) {
      responseHeaders['Set-Cookie'] = buildDeviceCookie(deviceId)
    }

    return Response.json({ sessionId: data.id }, { headers: responseHeaders })
  } catch (err) {
    console.error('Session create error:', err)
    return Response.json({ error: 'Failed to create session' }, { status: 500 })
  }
}
