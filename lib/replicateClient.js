/**
 * ProfileMuse — Replicate Image Generation Client
 *
 * Uses ideogram-ai/ideogram-character for best-in-class face-consistent photo generation.
 * Single reference image → full scene generation with preserved face identity.
 */

import Replicate from 'replicate'

const replicate = new Replicate({
  auth: process.env.REPLICATE_API_TOKEN,
})

const MODEL = 'ideogram-ai/ideogram-character'

/**
 * Generate an image and return { url, buffer }.
 */
export async function generateImage(
  primaryFaceUrl,
  additionalFaceUrls = [],
  prompt,
  negativePrompt,
  options = {}
) {
  const { isPremium = false, seed = null, renderingSpeed = null } = options
  const intSeed = seed && typeof seed === 'number' ? Math.floor(seed) : Math.floor(Math.random() * 2147483647)

  try {
    console.log(`[Replicate] Generating with ideogram-character...`)
    console.log(`[Replicate] Prompt (first 150 chars): ${prompt.substring(0, 150)}...`)

    // renderingSpeed from tier config takes precedence, default to 'Default'
    const speed = renderingSpeed || 'Default'

    const input = {
      prompt: prompt,
      character_reference_image: primaryFaceUrl,
      style_type: 'Realistic',
      rendering_speed: speed,
      aspect_ratio: '3:4',
      magic_prompt_option: 'Auto',
      seed: intSeed,
    }

    const output = await replicate.run(MODEL, { input })

    const url = extractUrl(output)
    console.log('[Replicate] ideogram-character SUCCESS. URL:', url)

    if (!url) throw new Error('ideogram-character returned no URL')

    const imageResponse = await fetch(url)
    if (!imageResponse.ok) throw new Error(`Failed to fetch generated image: HTTP ${imageResponse.status}`)
    const buffer = Buffer.from(await imageResponse.arrayBuffer())
    console.log(`[Replicate] Downloaded image buffer: ${buffer.length} bytes`)

    return { url, buffer }
  } catch (err) {
    console.error('[Replicate] ideogram-character failed:', err.message)
    throw err
  }
}

/**
 * Extract a URL from Replicate output, handling all SDK versions:
 * - Plain string URLs
 * - Arrays of strings/objects
 * - FileOutput objects (newer SDK) with .url() method or toString()
 */
function extractUrl(output) {
  if (!output) return null

  if (typeof output === 'string' && output.startsWith('http')) return output

  if (output && typeof output === 'object' && !Array.isArray(output)) {
    if (typeof output.url === 'function') return output.url()
    if (typeof output.url === 'string' && output.url.startsWith('http')) return output.url
    const str = String(output)
    if (str.startsWith('http')) return str
    if (output.image) return extractUrl(output.image)
    if (output.output) return extractUrl(output.output)
  }

  if (Array.isArray(output) && output.length > 0) {
    return extractUrl(output[0])
  }

  return null
}

export function buildNegativePrompt() {
  return '' // Ideogram Character handles quality internally; no negative prompt needed
}

/**
 * Studio VIP: upscale a finished photo 4x (about 4K on the long side from
 * Ideogram's ~1 MP output). Model is configured, never guessed:
 * REPLICATE_UPSCALE_MODEL = "owner/model:version". Returns null when not
 * configured or when the call fails, and the caller keeps the original.
 */
export async function upscaleImage(imageUrl) {
  const model = process.env.REPLICATE_UPSCALE_MODEL
  if (!model || !imageUrl) return null
  try {
    const output = await replicate.run(model, { input: { image: imageUrl, scale: 4, face_enhance: false } })
    const url = extractUrl(output)
    if (!url) return null
    const res = await fetch(url)
    if (!res.ok) return null
    return { url, buffer: Buffer.from(await res.arrayBuffer()) }
  } catch (err) {
    console.error('[Replicate] upscale failed:', err.message)
    return null
  }
}
