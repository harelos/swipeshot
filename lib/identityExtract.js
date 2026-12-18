import OpenAI from 'openai'

let client = null
const openai = () => (client ||= new OpenAI({ apiKey: process.env.OPENAI_API_KEY }))

const PROMPT = `You are a portrait photographer's assistant. Describe the person in this photo for wardrobe and lighting continuity. Output ONLY raw JSON:
{"hair":"color, length and style in 6 words","build":"slim/athletic/average/stocky/muscular","skin_tone":"e.g. warm olive","facial_hair":"none or brief","age_appearance":"e.g. mid-30s"}`

/** Reads one stored selfie (already moderated) and returns a short physical profile, or null. */
export async function extractPhysicalProfile(buffer) {
  if (!process.env.OPENAI_API_KEY || !buffer?.length) return null
  try {
    const response = await openai().chat.completions.create({
      model: 'gpt-4o-mini',
      max_tokens: 300,
      messages: [{ role: 'user', content: [
        { type: 'text', text: PROMPT },
        { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${buffer.toString('base64')}` } },
      ] }],
    })
    const text = response.choices[0].message.content.trim().replace(/```json|```/g, '').trim()
    const parsed = JSON.parse(text)
    const pick = (k) => (typeof parsed[k] === 'string' ? parsed[k].slice(0, 80) : undefined)
    return { hair: pick('hair'), build: pick('build'), skin_tone: pick('skin_tone'), facial_hair: pick('facial_hair'), age_appearance: pick('age_appearance') }
  } catch (error) {
    console.error('[Identity] extraction failed:', error.message)
    return null
  }
}
