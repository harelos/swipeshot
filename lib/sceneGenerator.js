import OpenAI from 'openai'

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY })

/**
 * Generates scene descriptions for Ideogram Character model.
 * Ideogram handles face identity via reference image.
 * Scenes should describe setting, clothing, lighting, mood — NOT the person's face.
 */
export async function generatePersonalizedScenes(profile, count = 2) {
  // Default profile if null/undefined (safety fallback)
  const p = profile || { hobbies: ['lifestyle'], vibe_words: ['confident', 'relaxed'], age: 'late 20s', preferred_settings: ['both'], impression_goal: 'approachable and confident' }
  try {
    const heroShotInstruction = count === 1
      ? `\nYou are choosing THE SINGLE BEST "hero shot" for this person's dating profile. Pick the ONE scene that:
- Maximizes first-impression appeal for their target audience
- Feels natural and approachable (golden hour outdoor shots or warm café-style work great)
- Shows personality through clothing and setting, not props or activities
- Would make someone stop scrolling and tap\n`
      : `\nWrite exactly ${count} photo scene prompts. Vary between settings and moods.\n`

    const prompt = `You are writing photo scene prompts for an AI model that generates realistic dating profile photos.

User profile:
- Hobbies: ${p.hobbies?.join(', ') || 'lifestyle'}
- Vibe: ${p.vibe_words?.join(', ') || 'confident, relaxed'}
- Age: ${p.age || 'late 20s'}
- Settings preference: ${p.preferred_settings?.join(', ') || 'both'}
- Impression goal: ${p.impression_goal || 'approachable and confident'}
${heroShotInstruction}
Each prompt:
- 1-3 sentences describing the SCENE, CLOTHING, LIGHTING, and MOOD
- NEVER describe the person's face, eyes, skin color, or facial features
- The model adds the face automatically from a reference photo
- Make each scene feel like a candid moment a friend captured
- Include specific environmental details and clothing

GOOD: "A candid photograph at a rooftop bar during golden hour, wearing a fitted dark henley with rolled sleeves, leaning against the railing with a relaxed smile, city skyline softly blurred behind."

BAD: "A handsome man with blue eyes and brown hair standing at a bar smiling warmly." (Don't describe face!)

Return ONLY a JSON object: {"scenes": ["scene1"${count > 1 ? ', "scene2", ...' : ''}]}`

    const response = await openai.chat.completions.create({
      model: 'gpt-4o-mini',
      messages: [
        { role: 'system', content: 'You write concise, vivid photo scene prompts. Never describe faces. Focus on setting, clothing, mood.' },
        { role: 'user', content: prompt }
      ],
      temperature: 0.85,
      response_format: { type: 'json_object' }
    })

    const content = response.choices[0].message.content
    const data = JSON.parse(content)
    const scenes = Array.isArray(data) ? data : (data.scenes || Object.values(data)[0])

    if (Array.isArray(scenes) && scenes.length >= count) {
      return scenes.slice(0, count)
    }

    // If we got at least 1 scene, use what we have
    if (Array.isArray(scenes) && scenes.length > 0) {
      return scenes.slice(0, count)
    }

    throw new Error('Invalid scenes format')
  } catch (err) {
    console.error('[SceneGenerator] Failed:', err.message)
    const hobby = profile.hobbies?.[0] || 'exploring the city'
    const fallbacks = [
      `Natural golden hour portrait outdoors in a park, wearing a well-fitted casual jacket, genuine warm smile and relaxed confident pose, soft bokeh background.`,
      `Cozy candid at a local coffee shop window seat, wearing a clean casual outfit, soft natural light.`,
    ]
    return fallbacks.slice(0, count)
  }
}
