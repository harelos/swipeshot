const BLOCKED_LIKELIHOODS = new Set(['LIKELY', 'VERY_LIKELY'])

export function evaluateSafeSearch(annotation) {
  if (!annotation) return { allowed: false, reason: 'Moderation returned no safety classification' }
  const blocked = ['adult', 'violence', 'racy'].find((category) => BLOCKED_LIKELIHOODS.has(annotation[category]))
  return blocked ? { allowed: false, reason: `Unsafe ${blocked} content` } : { allowed: true }
}

/**
 * Fails closed outside explicitly configured local mock mode. This function
 * accepts binary image data and never logs image contents or provider keys.
 */
export async function moderateImage(buffer) {
  if (process.env.NODE_ENV !== 'production' && process.env.MODERATION_MODE === 'mock') {
    return { allowed: true, provider: 'mock' }
  }

  const apiKey = process.env.GOOGLE_CLOUD_VISION_API_KEY
  if (!apiKey) return { allowed: false, unavailable: true, reason: 'Image moderation is not configured' }
  if (!Buffer.isBuffer(buffer) || buffer.length === 0) return { allowed: false, reason: 'Invalid image data' }

  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 12_000)
  try {
    const response = await fetch(`https://vision.googleapis.com/v1/images:annotate?key=${apiKey}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ requests: [{ image: { content: buffer.toString('base64') }, features: [{ type: 'SAFE_SEARCH_DETECTION' }] }] }),
      signal: controller.signal,
    })
    if (!response.ok) return { allowed: false, unavailable: true, reason: 'Image moderation is unavailable' }
    const data = await response.json()
    if (data?.responses?.[0]?.error) return { allowed: false, unavailable: true, reason: 'Image moderation is unavailable' }
    return { ...evaluateSafeSearch(data?.responses?.[0]?.safeSearchAnnotation), provider: 'google_vision' }
  } catch {
    return { allowed: false, unavailable: true, reason: 'Image moderation is unavailable' }
  } finally {
    clearTimeout(timeout)
  }
}
