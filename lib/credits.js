/**
 * Photo credits for one-time packs. 1 credit = 1 generated photo.
 * Credits never expire or reset (no monthly plans). Every change goes through
 * one atomic SQL update that can never take the balance below zero, and is
 * written to credit_ledger.
 */
import { PACKS, strongerPack } from './packs.js'

const QUALITY = {
  free: { renderingSpeed: 'Default', watermark: true, upscale: false, promptSuffix: 'Natural candid photograph, 35mm film look, true-to-life skin texture.' },
  starter: { renderingSpeed: 'Default', watermark: false, upscale: false, promptSuffix: 'Natural candid photograph, 35mm film look, true-to-life skin texture, sharp focus.' },
  refresh: { renderingSpeed: 'Quality', watermark: false, upscale: false, promptSuffix: 'Natural candid photograph, 35mm film look, true-to-life skin texture, sharp focus, high detail.' },
  vip: { renderingSpeed: 'Quality', watermark: false, upscale: true, promptSuffix: 'Natural candid editorial photograph, 35mm film look, true-to-life skin texture, high detail.' },
}
const LEGACY = { pro: 'refresh', premium: 'refresh', premium_plus: 'refresh', personal: 'vip' }

export function getTierConfig(pack) {
  return QUALITY[LEGACY[pack] || pack] || QUALITY.free
}

export async function getUserCredits(userId, db) {
  const { data, error } = await db.from('profiles').select('id, pack, photo_credits, regen_until, addons, is_paid').eq('id', userId).maybeSingle()
  if (error) throw new Error('Credits lookup failed')
  if (!data) return { pack: null, credits: 0, regenUntil: null, addons: [], isPaid: false }
  return {
    pack: data.pack || null,
    credits: data.photo_credits || 0,
    regenUntil: data.regen_until || null,
    addons: data.addons || [],
    isPaid: Boolean(data.pack),
  }
}

/** Atomic +/- on the balance. Returns the new balance, or null if it would go negative. */
export async function adjustCredits(db, { profileId, amount, reason, sessionId = null }) {
  const { data, error } = await db.rpc('adjust_credits', { p_profile_id: profileId, p_amount: amount })
  if (error) throw new Error(`Credit update failed: ${error.message}`)
  const balance = Array.isArray(data) ? data[0]?.photo_credits : data?.photo_credits
  if (balance === undefined || balance === null) return null
  await db.from('credit_ledger').insert({ user_id: profileId, session_id: sessionId, amount, reason, balance })
  return balance
}

export async function spendCredit(db, { profileId, sessionId, reason = 'generation' }) {
  return adjustCredits(db, { profileId, amount: -1, reason, sessionId })
}

export function regenAllowed(credits, now = new Date()) {
  if (credits.pack === 'vip' && credits.regenUntil && new Date(credits.regenUntil) > now) return { allowed: true, free: true }
  if (credits.credits > 0) return { allowed: true, free: false }
  return { allowed: false }
}

export { PACKS, strongerPack }
