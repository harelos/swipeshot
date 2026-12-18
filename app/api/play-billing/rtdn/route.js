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
    const purchaseToken = notification.subscriptionNotification?.purchaseToken || notification.oneTimeProductNotification?.purchaseToken
    if (!purchaseToken) return Response.json({ received: true, ignored: true })

    const sb = railwayAdmin()
    const { data: entitlement } = await sb.from('play_entitlements').select('profile_id, product_id, product_type').eq('purchase_token_hash', purchaseTokenHash(purchaseToken)).maybeSingle()
    if (!entitlement) return Response.json({ received: true, ignored: true })

    const catalog = getPlayBillingCatalog()
    const product = findPlayProduct(entitlement.product_id, entitlement.product_type)
    if (!catalog.configured || !product) throw new Error('Unconfigured product')
    const { data: profile } = await sb.from('profiles').select('id').eq('id', entitlement.profile_id).single()
    if (!profile) throw new Error('Profile not found')

    const verification = await verifyPlayPurchase({ packageName: catalog.packageName, product, purchaseToken })
    await applyPlayEntitlement(sb, { profile, product, tokenHash: purchaseTokenHash(purchaseToken), verification })
    await settlePlayPurchase({ packageName: catalog.packageName, product, purchaseToken, verification })
    return Response.json({ received: true })
  } catch (error) {
    console.error('Play RTDN processing failed:', error?.name || 'unknown')
    return Response.json({ error: 'Notification processing failed' }, { status: 500 })
  }
}
