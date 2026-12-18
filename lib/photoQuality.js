'use client'
/**
 * On-phone selfie checks, before anything is uploaded:
 * resolution, lighting (too dark / blown out / one side lit), sharpness
 * (variance of the Laplacian) and near-duplicates (difference hash).
 * Each photo is also shrunk to at most 1536 px and re-encoded as JPEG, so a
 * 6-photo upload is ~2 MB instead of up to 60 MB.
 */
export const MIN_SIDE_REJECT = 400
export const MIN_SIDE_WARN = 720
const MAX_SIDE = 1536

async function decode(file) {
  if (typeof createImageBitmap === 'function') {
    try { return await createImageBitmap(file, { imageOrientation: 'from-image' }) } catch { /* fall through */ }
  }
  const url = URL.createObjectURL(file)
  try {
    const img = new Image()
    img.decoding = 'async'
    img.src = url
    await img.decode()
    return img
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 0)
  }
}

function canvas(w, h) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  return [c, c.getContext('2d', { willReadFrequently: true })]
}

function gray(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data
  const g = new Float32Array(w * h)
  for (let i = 0, j = 0; i < d.length; i += 4, j++) g[j] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]
  return g
}

export function analyzeGray(g, w, h) {
  let sum = 0; let left = 0; let right = 0; let bright = 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = g[y * w + x]; sum += v
    if (x < w / 2) left += v; else right += v
    if (v > 245) bright++
  }
  const n = w * h
  const mean = sum / n
  const sideDiff = Math.abs(left - right) / (n / 2)
  let lapSum = 0; let lapSq = 0; let m = 0
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x
    const lap = g[i - w] + g[i + w] + g[i - 1] + g[i + 1] - 4 * g[i]
    lapSum += lap; lapSq += lap * lap; m++
  }
  const variance = lapSq / m - (lapSum / m) ** 2
  return { mean, sideDiff, sharpness: variance, blown: bright / n }
}

function dhash(ctx, src) {
  const [c, x] = canvas(9, 8)
  x.drawImage(src, 0, 0, 9, 8)
  const g = gray(x, 9, 8)
  let bits = ''
  for (let y = 0; y < 8; y++) for (let i = 0; i < 8; i++) bits += g[y * 9 + i] > g[y * 9 + i + 1] ? '1' : '0'
  return bits
}

export function hamming(a, b) { let d = 0; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++; return d }

export function verdict(m, w, h) {
  const issues = []
  const short = Math.min(w, h)
  if (short < MIN_SIDE_REJECT) return { status: 'reject', issues: ['Too small. Use a photo from your camera, not a screenshot.'] }
  if (short < MIN_SIDE_WARN) issues.push('Low resolution')
  if (m.mean < 60) issues.push('Too dark. Face a window')
  else if (m.mean > 215 || m.blown > 0.18) issues.push('Too bright')
  else if (m.sideDiff > 55) issues.push('Half your face is in shadow')
  if (m.sharpness < 25) issues.push('A little blurry')
  return { status: issues.length ? 'warn' : 'good', issues }
}

export async function prepareSelfie(file, existingHashes = []) {
  if (!/^image\//.test(file.type || 'image/')) return { status: 'reject', issues: ['Not a photo'] }
  let src
  try { src = await decode(file) } catch { return { status: 'reject', issues: ['This photo could not be opened. Try a JPEG or PNG.'] } }
  const w = src.width; const h = src.height
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h))
  const [out, octx] = canvas(Math.round(w * scale), Math.round(h * scale))
  octx.drawImage(src, 0, 0, out.width, out.height)

  const aw = 160; const ah = Math.max(1, Math.round((h / w) * 160))
  const [, actx] = canvas(aw, ah)
  actx.drawImage(src, 0, 0, aw, ah)
  const metrics = analyzeGray(gray(actx, aw, ah), aw, ah)
  const hash = dhash(actx, src)
  const result = verdict(metrics, w, h)
  if (result.status !== 'reject' && existingHashes.some((x) => hamming(x, hash) <= 4)) {
    result.status = 'reject'
    result.issues = ['Same as another photo. Pick a different one.']
  }
  src.close?.()
  const dataUrl = out.toDataURL('image/jpeg', 0.86)
  return { ...result, hash, width: w, height: h, preview: dataUrl, base64: dataUrl.split(',')[1], metrics }
}
