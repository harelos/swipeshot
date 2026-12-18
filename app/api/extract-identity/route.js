import OpenAI from 'openai'
import { moderateImage } from '@/lib/imageModeration'
import { checkIpRateLimit, verifyApiRequest } from '@/lib/apiAuth'

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY })

export async function POST(request) {
  const auth = verifyApiRequest(request)
  if (!auth.ok) return Response.json({ error: auth.error }, { status: auth.status })
  const rateLimit = checkIpRateLimit(request, 'upload')
  if (!rateLimit.allowed) return Response.json({ error: 'Too many requests. Please try again later.' }, { status: 429 })
  try {
    const { photos } = await request.json()
    if (!photos?.length) return Response.json({ error: 'No photos provided' }, { status: 400 })

    // Do not send unsafe reference images to any downstream provider. This
    // endpoint runs before a database session exists, so it applies the same
    // fail-closed moderation gate directly to the submitted image bytes.
    for (const photo of photos.slice(0, 6)) {
      const buffer = Buffer.from(photo || '', 'base64')
      if (!buffer.length || buffer.length > 10 * 1024 * 1024) {
        return Response.json({ error: 'Invalid reference photo' }, { status: 400 })
      }
      const moderation = await moderateImage(buffer)
      if (!moderation.allowed) {
        return Response.json({ error: moderation.reason }, { status: moderation.unavailable ? 503 : 422 })
      }
    }

    const content = [
      {
        type: 'text',
        text: `You are a portrait photographer's assistant. Analyze this photo and output ONLY a raw JSON object (no markdown, no commentary):

{
  "face_shape": "oval/square/heart/round/diamond — pick one",
  "jawline": "soft/defined/sharp",
  "eyes": "shape + exact color in 4-6 words",
  "eyebrows": "thick/thin/arched/straight/bushy/groomed",
  "nose": "brief 4-word description",
  "lips": "brief 4-word description",
  "skin_tone": "e.g. warm olive, light fair, deep brown",
  "facial_hair": "none OR brief description",
  "hair": "color, length and style in 6 words",
  "build": "slim/athletic/average/stocky/muscular",
  "age_appearance": "e.g. mid-30s",
  "distinctive_features": "any moles/scars/dimples or 'none'",
  "overall_impression": "one sentence physical summary"
}`,
      },
      ...photos.slice(0, 1).map((base64) => ({
        type: 'image_url',
        image_url: { url: `data:image/jpeg;base64,${base64}` },
      })),
    ]

    const response = await openai.chat.completions.create({
      model: 'gpt-4o-mini',
      max_tokens: 1200,
      messages: [{ role: 'user', content }],
    })

    const text = response.choices[0].message.content.trim()
    const clean = text.replace(/```json|```/g, '').trim()
    const physicalProfile = JSON.parse(clean)

    return Response.json({ physicalProfile })
  } catch (err) {
    console.error('Identity extraction error:', err)
    return Response.json({ error: 'Extraction failed' }, { status: 500 })
  }
}
