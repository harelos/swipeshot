import { verifyApiRequest } from '@/lib/apiAuth'
import { supabaseAdmin } from '@/lib/supabase'
import OpenAI from 'openai'

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY })

export async function POST(request) {
  const auth = verifyApiRequest(request)
  if (!auth.ok) return Response.json({ error: auth.error }, { status: auth.status })

  try {
    const { sessionId } = await request.json()
    if (!sessionId) return Response.json({ error: 'Missing sessionId' }, { status: 400 })

    const sb = supabaseAdmin()
    const { data: session } = await sb.from('sessions').select('personality_profile, user_id').eq('id', sessionId).single()
    if (!session) return Response.json({ error: 'Session not found' }, { status: 404 })

    const profile = session.personality_profile
    if (!profile) return Response.json({ error: 'No personality data' }, { status: 400 })

    const completion = await openai.chat.completions.create({
      model: 'gpt-4o-mini',
      temperature: 0.9,
      max_tokens: 600,
      messages: [
        {
          role: 'system',
          content: `You are a dating profile bio writer. Write 3 short dating app bios (each 20-40 words max) based on the user's personality data. Each bio should have a different tone:

1. "witty" — clever, playful, makes them smile
2. "genuine" — warm, real, approachable
3. "bold" — confident, direct, intriguing

Rules:
- Sound human, not AI-written
- No clichés ("love to laugh", "partner in crime", "fluent in sarcasm")
- Reference specific hobbies/interests from their data
- Each bio should work standalone on Tinder/Hinge/Bumble
- No emojis in the bio text

Return JSON: {"bios": [{"style": "witty", "text": "..."}, {"style": "genuine", "text": "..."}, {"style": "bold", "text": "..."}]}`
        },
        {
          role: 'user',
          content: `Personality data: ${JSON.stringify(profile)}`
        }
      ],
      response_format: { type: 'json_object' },
    })

    const result = JSON.parse(completion.choices[0].message.content)
    return Response.json({ bios: result.bios })
  } catch (err) {
    console.error('Bio generation error:', err)
    return Response.json({ error: 'Failed to generate bios' }, { status: 500 })
  }
}
