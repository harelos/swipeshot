import { findPlayProduct, getPlayBillingCatalog } from './playBillingConfig.js'
import { purchaseTokenHash } from './googlePlayVerifier.js'
import { applyPlayEntitlement } from './playEntitlements.js'

/**
 * Refunds and chargebacks ("voided purchases") take back the photos not yet made.
 * Two doors reach this: the Pub/Sub RTDN push (when Play Console has a topic) and
 * an hourly read of the Play Voided Purchases API, which needs no Pub/Sub at all.
 * Both are safe to repeat: applyPlayEntitlement takes back credits only while the
 * entitlement is still 'active', so a second report of the same refund is a no-op.
 */
export async function revokeVoidedPurchase(db, { purchaseToken, orderId = null }) {
  if (!purchaseToken) return 'ignored'
  const tokenHash = purchaseTokenHash(purchaseToken)
  const { data: entitlement } = await db.from('play_entitlements').select('profile_id, product_id, product_type, session_id, status').eq('purchase_token_hash', tokenHash).maybeSingle()
  if (!entitlement) return 'unknown'
  if (entitlement.status !== 'active') return 'already'
  const product = findPlayProduct(entitlement.product_id, entitlement.product_type)
  if (!product) throw new Error('Unconfigured product')
  const { data: profile } = await db.from('profiles').select('id, pack, addons').eq('id', entitlement.profile_id).single()
  if (!profile) throw new Error('Profile not found')
  await applyPlayEntitlement(db, { profile, product, tokenHash, verification: { status: 'revoked', paid: false, orderId }, sessionId: entitlement.session_id })
  return 'revoked'
}

/** Reads Play's voided purchases of the last `windowDays` and revokes each one we granted. */
export async function pollVoidedPurchases(db, { api, packageName, now = new Date(), windowDays = 7 }) {
  const startTime = String(now.getTime() - windowDays * 86400000)
  const counts = { seen: 0, revoked: 0, already: 0, unknown: 0, ignored: 0 }
  let token
  do {
    const { data } = await api.purchases.voidedpurchases.list({ packageName, startTime, maxResults: 1000, token })
    for (const v of data?.voidedPurchases || []) {
      counts.seen++
      counts[await revokeVoidedPurchase(db, { purchaseToken: v.purchaseToken, orderId: v.orderId || null })]++
    }
    token = data?.tokenPagination?.nextPageToken
  } while (token)
  return counts
}

const HOUR = 60 * 60 * 1000

export function startVoidedSchedule({ intervalMs = HOUR, firstRunMs = 2 * 60 * 1000 } = {}) {
  if (globalThis.__pmVoidedStarted) return false
  if (!process.env.DATABASE_URL || !process.env.GOOGLE_PLAY_SERVICE_ACCOUNT_JSON_BASE64) {
    console.warn('[Refunds] hourly check not scheduled: database or Play service account not configured')
    return false
  }
  globalThis.__pmVoidedStarted = true
  const tick = async () => {
    try {
      const catalog = getPlayBillingCatalog()
      if (!catalog.configured) return
      const { railwayAdmin } = await import('./railwayClient.js')
      const { playPublisher } = await import('./googlePlayVerifier.js')
      const counts = await pollVoidedPurchases(railwayAdmin(), { api: playPublisher(), packageName: catalog.packageName })
      globalThis.__pmVoidedLast = { at: new Date().toISOString(), ...counts }
      if (counts.revoked) console.log('[Refunds] revoked', counts.revoked, 'refunded purchase(s)')
    } catch (error) {
      globalThis.__pmVoidedLast = { at: new Date().toISOString(), error: error.message }
      console.error('[Refunds] hourly check failed:', error.message)
    }
  }
  setTimeout(tick, firstRunMs).unref?.()
  setInterval(tick, intervalMs).unref?.()
  return true
}
