import { opaqueHash } from './googlePlayVerifier'
import { provisionCredits } from './credits'

export async function profileForSession(sb, sessionId) {
  const { data: session, error } = await sb.from('sessions').select('id, user_id').eq('id', sessionId).maybeSingle()
  if (error) throw new Error('Session lookup failed')
  if (!session) return null
  const { data: profile } = await sb.from('profiles').select('id, tier, is_paid, entitlement_status').eq('id', session.user_id).maybeSingle()
  return profile ? { session, profile } : { session, profile: null }
}

export async function applyPlayEntitlement(sb, { profile, product, tokenHash, verification }) {
  const existing = await sb.from('play_entitlements').select('status, tier').eq('purchase_token_hash', tokenHash).maybeSingle()
  if (existing.error) throw new Error('Entitlement lookup failed')

  const entitlement = {
    profile_id: profile.id,
    source: 'google_play',
    product_id: product.id,
    product_type: product.type,
    tier: product.tier,
    purchase_token_hash: tokenHash,
    order_id_hash: verification.orderId ? opaqueHash(verification.orderId) : null,
    status: verification.status,
    is_paid: verification.paid,
    expires_at: verification.expiresAt,
    last_verified_at: new Date().toISOString(),
  }
  const { error: entitlementError } = await sb.from('play_entitlements').upsert(entitlement, { onConflict: 'purchase_token_hash' })
  if (entitlementError) throw new Error('Entitlement persistence failed')

  const { error: profileError } = await sb.from('profiles').update({
    tier: verification.paid ? product.tier : 'free',
    is_paid: verification.paid,
    billing_source: 'google_play',
    entitlement_status: verification.status,
    entitlement_updated_at: new Date().toISOString(),
  }).eq('id', profile.id)
  if (profileError) throw new Error('Profile entitlement update failed')

  if (verification.paid && (!existing.data || existing.data.status !== 'active' || existing.data.tier !== product.tier)) {
    await provisionCredits(profile.id, product.tier, sb)
  }

  return { tier: verification.paid ? product.tier : 'free', isPaid: verification.paid, status: verification.status, expiresAt: verification.expiresAt }
}
