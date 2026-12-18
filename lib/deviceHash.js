'use client'
/**
 * A coarse device signal: SHA-256 of stable browser and screen properties.
 * It is not an identity and holds no personal data. The server uses it only
 * together with the uid, the device cookie and the IP to rate-limit the
 * free preview.
 */
let cached = null

export async function deviceHash() {
  if (cached) return cached
  try {
    const n = typeof navigator !== 'undefined' ? navigator : {}
    const s = typeof screen !== 'undefined' ? screen : {}
    const parts = [
      n.userAgent, n.language, (n.languages || []).join(','), n.platform, n.hardwareConcurrency, n.deviceMemory, n.maxTouchPoints,
      s.width, s.height, s.colorDepth, typeof devicePixelRatio !== 'undefined' ? devicePixelRatio : '',
      Intl.DateTimeFormat().resolvedOptions().timeZone,
    ].map((v) => String(v ?? '')).join('|')
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(parts))
    cached = Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('')
  } catch {
    cached = ''
  }
  return cached
}
