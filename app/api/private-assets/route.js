import { getPrivateObject, verifyPrivateAssetToken } from '@/lib/privateStorage'

export async function GET(request) {
  const token = new URL(request.url).searchParams.get('token')
  const asset = verifyPrivateAssetToken(token)
  if (!asset) return new Response('Not found', { status: 404 })
  try {
    const content = await getPrivateObject(asset.bucket, asset.key)
    return new Response(content, { headers: { 'Content-Type': 'image/webp', 'Cache-Control': 'private, no-store' } })
  } catch {
    return new Response('Not found', { status: 404 })
  }
}
