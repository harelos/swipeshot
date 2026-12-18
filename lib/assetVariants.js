/**
 * What the browser may receive for a generated photo:
 *  - orig: the clean file, only after a pack is bought
 *  - wm:   the one free preview, watermark burned into the pixels
 *  - blur: the 3 locked previews, a 40 px wide copy (the screen adds blur(10px))
 * The clean original of a locked or free photo never leaves the server.
 */
import sharp from 'sharp'
import { readFile } from 'fs/promises'
import path from 'path'

export const VARIANTS = new Set(['orig', 'wm', 'blur'])
let mark = null

async function watermarkImage() {
  if (!mark) mark = await readFile(path.join(process.cwd(), 'assets', 'watermark.png'))
  return mark
}

export async function renderVariant(buffer, variant) {
  if (variant === 'orig') return buffer
  if (variant === 'blur') {
    return sharp(buffer).resize({ width: 40, withoutEnlargement: true }).blur(1.5).webp({ quality: 45 }).toBuffer()
  }
  if (variant === 'wm') {
    const base = sharp(buffer)
    const { width = 1024, height = 1365 } = await base.metadata()
    const markWidth = Math.round(width * 0.42)
    const stamp = await sharp(await watermarkImage()).resize({ width: markWidth }).toBuffer()
    const meta = await sharp(stamp).metadata()
    const margin = Math.round(width * 0.03)
    return sharp(buffer)
      .composite([{ input: stamp, left: Math.max(0, width - markWidth - margin), top: Math.max(0, height - (meta.height || 40) - margin) }])
      .webp({ quality: 86 })
      .toBuffer()
  }
  throw new Error('Unknown variant')
}

export async function toWebp(buffer) {
  return sharp(buffer).webp({ quality: 92 }).toBuffer()
}

/** Which variant a photo gets for this viewer. */
export function variantFor(photo, { paid }) {
  if (paid) return 'orig'
  if (photo.is_locked) return 'blur'
  return 'wm'
}
