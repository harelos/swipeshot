import OpenAI from 'openai'
import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { getUserCredits } from '@/lib/credits'
import { PACKS } from '@/lib/packs'
import { recommendedOrder } from '@/lib/photoOrder'
import { vibeById } from '@/lib/vibes'

let client = null
const openai = () => (client ||= new OpenAI({ apiKey: process.env.OPENAI_API_KEY }))

/** Full Profile Refresh and Studio VIP: bio, Hinge/Bumble prompt answers, photo order. */
export async function POST(request) {
  const guard = await guardRequest(request, { operation: 'bio' })
  if (!guard.ok) return denyResponse(guard)
  try {
    const { sessionId } = await request.json()
    const db = railwayAdmin()
    const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at, personality_profile', guard.user)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const credits = await getUserCredits(ownership.session.user_id, db)
    if (!credits.pack || !PACKS[credits.pack]?.bios) return Response.json({ error: 'Included in Full Profile Refresh and Studio VIP', code: 'NOT_IN_PACK' }, { status: 402 })

    const shoot = ownership.session.personality_profile || {}
    const vibes = (shoot.vibes || []).map((id) => vibeById(id)?.label).filter(Boolean)
    const { data: photos } = await db.from('generated_photos').select('id, vibe, is_preview, preview_rank, created_at').eq('session_id', sessionId)
    const order = recommendedOrder(photos || [])

    const completion = await openai().chat.completions.create({
      model: 'gpt-4o-mini',
      temperature: 0.8,
      max_tokens: 700,
      response_format: { type: 'json_object' },
      messages: [
        { role: 'system', content: `You write dating profile text that sounds like a real person, not AI. No cliches ("love to laugh", "partner in crime", "fluent in sarcasm"), no emojis, no claims about job, income, height or anything not given. Keep it specific to the vibes. Return JSON: {"bios":[{"style":"warm","text":"..."},{"style":"playful","text":"..."},{"style":"direct","text":"..."}],"prompts":[{"app":"Hinge","prompt":"...","answer":"..."},{"app":"Hinge","prompt":"...","answer":"..."},{"app":"Hinge","prompt":"...","answer":"..."},{"app":"Bumble","prompt":"...","answer":"..."}]}. Bios 20-40 words. Answers under 25 words. Use real Hinge prompts such as "A perfect Sunday", "I geek out on", "Together, we could".` },
        { role: 'user', content: `Who: ${shoot.gender || 'person'}, ${shoot.ageVibe || ''}. Vibes they picked: ${vibes.join(', ') || 'everyday life'}.` },
      ],
    })
    const result = JSON.parse(completion.choices[0].message.content)
    return Response.json({ bios: result.bios || [], prompts: result.prompts || [], order })
  } catch (err) {
    console.error('Bio generation error:', err?.message || 'unknown')
    return Response.json({ error: 'Failed to write your profile text' }, { status: 500 })
  }
}
