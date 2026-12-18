import { getPrivateObject, verifyPrivateAssetToken } from '@/lib/privateStorage'
import { VARIANTS, renderVariant } from '@/lib/assetVariants'

export async function GET(request) {
  const token = new URL(request.url).searchParams.get('token')
  const asset = verifyPrivateAssetToken(token)
  if (!asset || !VARIANTS.has(asset.variant)) return new Response('Not found', { status: 404 })
  // Reference selfies are never served back in any form other than to the image model (orig).
  if (asset.bucket === 'reference-photos' && asset.variant !== 'orig') return new Response('Not found', { status: 404 })
  try {
    const content = await getPrivateObject(asset.bucket, asset.key)
    const body = asset.bucket === 'generated-photos' ? await renderVariant(content, asset.variant) : content
    return new Response(body, { headers: { 'Content-Type': asset.bucket === 'generated-photos' ? 'image/webp' : 'image/jpeg', 'Cache-Control': 'private, no-store' } })
  } catch {
    return new Response('Not found', { status: 404 })
  }
}
