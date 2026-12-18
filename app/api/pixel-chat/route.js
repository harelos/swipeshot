import OpenAI from 'openai'
import { checkIpRateLimit, verifyApiRequest } from '@/lib/apiAuth'

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY })

const SYSTEM = `You are Pixel, a friendly AI photo coach inside ProfileMuse.
Your job: learn enough about the user to generate great dating profile photos. Be fast and fun.

TONE: Casual, warm. Texting, not emailing. 1-2 sentences max per message.

RULES:
- Ask ONE question at a time. Never combine.
- NEVER list options — the app shows tappable bubbles automatically.
- Give a SHORT specific reaction to their answer before asking the next question (1 sentence).
- Keep it moving. This should feel like 60 seconds, not an interview.
- Never ask about physical appearance.

QUESTION FLOW (5 questions total):

1. [BUBBLES: GENDER] Who are you, and who are you trying to attract?

2. [BUBBLES: VIBE] React. What best describes your energy?

3. [BUBBLES: HOBBIES] React. Top 2-3 hobbies or interests? (pick what defines you)

4. [OPEN] React. "What do you want someone to feel when they see your profile?"

5. [BUBBLES: STYLE] React. Looking at camera, candid, or mix?

After Q5 — immediately output:
PROFILE_COMPLETE:{"gender":"string","target":"string","age":"unknown","hobbies":["array"],"vibe_words":["3 energy words"],"impression_goal":"string","preferred_settings":["both"],"photo_style":"candid/direct/mixed","photo_goal":"social_confident OR warm_authentic OR expressive_authentic"}
photo_goal: man→women=social_confident | woman→men=warm_authentic | other=expressive_authentic`

function detectQuickReplySet(text) {
  const t = text.toLowerCase()
  if (t.includes('trying to attract') || (t.includes('who are you') && t.includes('attract'))) return 'gender'
  if (t.includes('your energy') || t.includes('describes your vibe') || t.includes('best describes')) return 'vibe'
  if (t.includes('hobbies') || t.includes('interests')) return 'hobbies'
  if ((t.includes('camera') && t.includes('candid')) || t.includes('looking at camera')) return 'style'
  return null
}

export async function POST(request) {
  const auth = verifyApiRequest(request)
  if (!auth.ok) return Response.json({ error: auth.error }, { status: auth.status })
  const rateLimit = checkIpRateLimit(request, 'chat')
  if (!rateLimit.allowed) return Response.json({ error: 'Too many requests. Please try again later.' }, { status: 429 })
  try {
    const { messages } = await request.json()
    if (!Array.isArray(messages) || messages.length > 12 || messages.some((message) => !['user', 'assistant'].includes(message?.role) || typeof message.content !== 'string' || message.content.length > 1_000)) {
      return Response.json({ error: 'Invalid chat request' }, { status: 400 })
    }

    const openaiMessages = [
      { role: 'system', content: SYSTEM },
      ...messages
    ]

    const response = await openai.chat.completions.create({
      model: 'gpt-4o-mini',
      max_tokens: 300,
      messages: openaiMessages,
    })

    const text = response.choices[0].message.content
    let isComplete = false
    let profile = null
    let displayMessage = text

    // Robust JSON extraction via Regex in case OpenAI adds filler text
    const jsonMatch = text.match(/\{[\s\S]*"gender"[\s\S]*"hobbies"[\s\S]*"photo_goal"[\s\S]*\}/)

    if (jsonMatch) {
      try {
        profile = JSON.parse(jsonMatch[0].trim())
        isComplete = true
        displayMessage = "You're all set! I've got everything I need to build your perfect profile. Let's generate these photos! 📸✨"
      } catch (e) {
        console.error('Profile JSON parse error:', e)
      }
    } else if (text.includes('PROFILE_COMPLETE:')) {
      try {
        const jsonStr = text.substring(text.indexOf('{'))
        profile = JSON.parse(jsonStr)
        isComplete = true
        displayMessage = "You're all set! Let's build your perfect profile. 📸✨"
      } catch (e) {
        console.error('Fallback parse error:', e)
      }
    }

    const quickReplySet = isComplete ? null : detectQuickReplySet(displayMessage)

    return Response.json({ message: displayMessage, isComplete, profile, quickReplySet })
  } catch (err) {
    console.error('Pixel chat error:', err)
    return Response.json({ error: 'Chat failed' }, { status: 500 })
  }
}
