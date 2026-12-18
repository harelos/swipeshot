import { railwayAdmin } from '@/lib/railwayClient'
import { findPlayProduct, getPlayBillingCatalog } from '@/lib/playBillingConfig'
import { purchaseTokenHash, settlePlayPurchase, verifyPlayPurchase } from '@/lib/googlePlayVerifier'
import { applyPlayEntitlement, profileForSession } from '@/lib/playEntitlements'
import { requireSessionOwnership } from '@/lib/sessionOwnership'

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

export async function POST(request) {
  try {
    const { sessionId, productId, productType, purchaseToken } = await request.json()
    if (!UUID.test(sessionId || '') || typeof purchaseToken !== 'string' || purchaseToken.length < 20) {
      return Response.json({ error: 'Invalid purchase verification request' }, { status: 400 })
    }
    const catalog = getPlayBillingCatalog()
    const product = findPlayProduct(productId, productType)
    if (!catalog.configured || !product) return Response.json({ error: 'Purchase product is not configured' }, { status: 503 })

    const sb = railwayAdmin()
    const ownership = await requireSessionOwnership(request, sb, sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const record = await profileForSession(sb, sessionId)
    if (!record) return Response.json({ error: 'Session not found' }, { status: 404 })
    if (!record.profile) return Response.json({ error: 'Register an email before purchasing' }, { status: 409 })

    const verification = await verifyPlayPurchase({ packageName: catalog.packageName, product, purchaseToken })
    const entitlement = await applyPlayEntitlement(sb, {
      profile: record.profile,
      product,
      tokenHash: purchaseTokenHash(purchaseToken),
      verification,
    })
    await settlePlayPurchase({ packageName: catalog.packageName, product, purchaseToken, verification })
    return Response.json({ verified: true, ...entitlement })
  } catch (error) {
    console.error('Play purchase verification failed:', error?.name || 'unknown')
    return Response.json({ error: 'Purchase could not be verified' }, { status: 502 })
  }
}
