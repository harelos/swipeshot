import { opaqueHash } from './googlePlayVerifier.js'
import { adjustCredits } from './credits.js'
import { ADDONS, FREE_PREVIEW, PACKS, strongerPack } from './packs.js'
import { PAID_PHOTOS_TTL_DAYS } from './cleanup.js'

export async function profileForSession(db, sessionId) {
  const { data: session, error } = await db.from('sessions').select('id, user_id, pack').eq('id', sessionId).maybeSingle()
  if (error) throw new Error('Session lookup failed')
  if (!session) return null
  const { data: profile } = await db.from('profiles').select('id, pack, photo_credits, addons, regen_until, entitlement_status').eq('id', session.user_id).maybeSingle()
  return { session, profile: profile || null }
}

function creditsFor(sku) {
  return PACKS[sku]?.photos || ADDONS[sku]?.photos || 0
}

/**
 * Applies a verified Google Play purchase. Idempotent per purchase token: the
 * credit grant is claimed with one conditional UPDATE, so the purchase
 * listener and the direct confirm can both call this without a double grant.
 */
export async function applyPlayEntitlement(db, { profile, product, tokenHash, verification, sessionId = null, now = new Date() }) {
  const existing = await db.from('play_entitlements').select('status, credits_granted').eq('purchase_token_hash', tokenHash).maybeSingle()
  if (existing.error) throw new Error('Entitlement lookup failed')

  const row = {
    profile_id: profile.id,
    source: 'google_play',
    product_id: product.id,
    product_type: product.type,
    tier: product.sku,
    purchase_token_hash: tokenHash,
    order_id_hash: verification.orderId ? opaqueHash(verification.orderId) : null,
    status: verification.status,
    is_paid: verification.paid,
    expires_at: null,
    last_verified_at: now.toISOString(),
    session_id: sessionId,
  }
  // credits_granted is never written here (column default 0): an upsert must not reset a claimed grant.
  const { error: upsertError } = await db.from('play_entitlements').upsert(row, { onConflict: 'purchase_token_hash' })
  if (upsertError) throw new Error('Entitlement persistence failed')

  const grant = creditsFor(product.sku)
  let granted = false
  let unlockedPreviews = 0

  if (verification.paid && grant > 0) {
    const claim = await db.rpc('claim_entitlement_grant', { p_token_hash: tokenHash, p_credits: grant })
    if (claim.error) throw new Error('Grant claim failed')
    granted = Boolean(Array.isArray(claim.data) ? claim.data[0] : claim.data)
    if (granted) {
      await adjustCredits(db, { profileId: profile.id, amount: grant, reason: `purchase:${product.sku}`, sessionId })
      const update = { is_paid: true, billing_source: 'google_play', entitlement_status: 'active', entitlement_updated_at: now.toISOString() }
      if (PACKS[product.sku]) {
        update.pack = strongerPack(profile.pack, product.sku)
        update.tier = update.pack
        if (PACKS[product.sku].regenDays) update.regen_until = new Date(now.getTime() + PACKS[product.sku].regenDays * 86400000).toISOString()
      } else {
        update.addons = Array.from(new Set([...(profile.addons || []), product.sku]))
      }
      const { error } = await db.from('profiles').update(update).eq('id', profile.id)
      if (error) throw new Error('Profile entitlement update failed')

      if (sessionId) {
        const sessionUpdate = { expires_at: new Date(now.getTime() + PAID_PHOTOS_TTL_DAYS * 86400000).toISOString() }
        const { data: session } = await db.from('sessions').select('id, pack, generation_target').eq('id', sessionId).maybeSingle()
        const target = session?.generation_target || 0
        if (PACKS[product.sku]) sessionUpdate.generation_target = Math.max(target, PACKS[product.sku].photos)
        else { sessionUpdate.generation_target = Math.max(target, FREE_PREVIEW.photos) + grant; sessionUpdate.addon_from = Math.max(target, FREE_PREVIEW.photos) }
        if (PACKS[product.sku] && session && !session.pack) {
          // The free previews become part of the pack: unlock them and count them.
          const { data: previews } = await db.from('generated_photos').select('id').eq('session_id', sessionId).eq('is_preview', true)
          unlockedPreviews = Math.min((previews || []).length, FREE_PREVIEW.photos, grant)
          if (unlockedPreviews) await adjustCredits(db, { profileId: profile.id, amount: -unlockedPreviews, reason: 'preview_unlock', sessionId })
          await db.from('generated_photos').update({ is_locked: false, is_watermarked: false }).eq('session_id', sessionId)
          sessionUpdate.pack = product.sku
        }
        await db.from('sessions').update(sessionUpdate).eq('id', sessionId)
      }
    }
  } else if (!verification.paid && existing.data?.credits_granted > 0 && existing.data.status === 'active') {
    // Refunded or voided after the grant: take back what is still unspent.
    const { data: current } = await db.from('profiles').select('photo_credits').eq('id', profile.id).maybeSingle()
    const takeBack = Math.min(existing.data.credits_granted, current?.photo_credits || 0)
    if (takeBack > 0) await adjustCredits(db, { profileId: profile.id, amount: -takeBack, reason: `revoked:${product.sku}` })
    await db.from('profiles').update({ entitlement_status: verification.status, entitlement_updated_at: now.toISOString() }).eq('id', profile.id)
  }

  const { data: after } = await db.from('profiles').select('pack, photo_credits, addons').eq('id', profile.id).maybeSingle()
  return {
    sku: product.sku,
    granted,
    unlockedPreviews,
    pack: after?.pack || null,
    credits: after?.photo_credits || 0,
    addons: after?.addons || [],
    isPaid: Boolean(after?.pack),
    status: verification.status,
  }
}
