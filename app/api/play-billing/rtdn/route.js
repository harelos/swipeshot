import { OAuth2Client } from 'google-auth-library'
import { railwayAdmin } from '@/lib/railwayClient'
import { findPlayProduct, getPlayBillingCatalog } from '@/lib/playBillingConfig'
import { purchaseTokenHash, settlePlayPurchase, verifyPlayPurchase } from '@/lib/googlePlayVerifier'
import { applyPlayEntitlement } from '@/lib/playEntitlements'

async function trustedPush(request) {
  const audience = process.env.GOOGLE_PLAY_RTDN_AUDIENCE
  const sender = process.env.GOOGLE_PLAY_RTDN_PUSH_SERVICE_ACCOUNT
  const token = request.headers.get('authorization')?.replace(/^Bearer\s+/i, '')
  if (!audience || !sender || !token) return false
  const ticket = await new OAuth2Client().verifyIdToken({ idToken: token, audience })
  const payload = ticket.getPayload()
  return payload?.email_verified === true && payload.email === sender
}

export async function POST(request) {
  try {
    if (!(await trustedPush(request))) return Response.json({ error: 'Unauthorized' }, { status: 401 })
    const body = await request.json()
    const notification = JSON.parse(Buffer.from(body?.message?.data || '', 'base64').toString('utf8'))
    const voided = notification.voidedPurchaseNotification
    const purchaseToken = voided?.purchaseToken || notification.oneTimeProductNotification?.purchaseToken
    if (!purchaseToken) return Response.json({ received: true, ignored: true })

    const db = railwayAdmin()
    const tokenHash = purchaseTokenHash(purchaseToken)
    const { data: entitlement } = await db.from('play_entitlements').select('profile_id, product_id, product_type, session_id').eq('purchase_token_hash', tokenHash).maybeSingle()
    if (!entitlement) return Response.json({ received: true, ignored: true })

    const catalog = getPlayBillingCatalog()
    const product = findPlayProduct(entitlement.product_id, entitlement.product_type)
    if (!catalog.configured || !product) throw new Error('Unconfigured product')
    const { data: profile } = await db.from('profiles').select('id, pack, addons').eq('id', entitlement.profile_id).single()
    if (!profile) throw new Error('Profile not found')

    // A refund or chargeback arrives as a voided purchase: that is authoritative.
    const verification = voided
      ? { status: 'revoked', paid: false, orderId: voided.orderId || null }
      : await verifyPlayPurchase({ packageName: catalog.packageName, product, purchaseToken })
    await applyPlayEntitlement(db, { profile, product, tokenHash, verification, sessionId: entitlement.session_id })
    if (!voided) await settlePlayPurchase({ packageName: catalog.packageName, product, purchaseToken, verification })
    return Response.json({ received: true })
  } catch (error) {
    console.error('Play RTDN processing failed:', error?.name || 'unknown')
    return Response.json({ error: 'Notification processing failed' }, { status: 500 })
  }
}
