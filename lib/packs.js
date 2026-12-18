/**
 * One-time photo packs (no subscriptions). Prices shown in the app come from
 * Google Play (localized); the USD list prices below are the fallback text and
 * what Play Console products should be created with.
 *
 * A pack's photo count INCLUDES the 4 free previews it unlocks.
 */
export const FREE_PREVIEW = { photos: 4, revealed: 1 }

export const PACKS = {
  starter: {
    id: 'starter', rank: 1, name: 'Starter Pack', listPrice: '$9.99', photos: 12, vibeCount: 3, quality: 'HD',
    bios: false, prompts: false, photoOrder: false, regenDays: 0,
    features: ['12 HD photos across your 3 vibes', 'No watermark', 'Your 4 previews unlocked now'],
  },
  refresh: {
    id: 'refresh', rank: 2, name: 'Full Profile Refresh', listPrice: '$24.99', photos: 36, vibeCount: 8, quality: 'HD', popular: true,
    bios: true, prompts: true, photoOrder: true, regenDays: 0,
    features: ['36 HD photos across 8 vibes', 'Hinge & Bumble bio + prompt answers', 'Recommended photo order', 'Your 4 previews unlocked now'],
  },
  vip: {
    id: 'vip', rank: 3, name: 'Studio VIP', listPrice: '$49.99', photos: 80, vibeCount: 8, quality: '4K',
    bios: true, prompts: true, photoOrder: true, regenDays: 7, regenFairUsePerDay: 40,
    features: ['80 photos in 4K across 8 vibes', 'Unlimited regenerations for 7 days (fair use)', 'Bio, prompt answers and photo order', 'Your 4 previews unlocked now'],
  },
}

export const ADDONS = {
  travel15: {
    id: 'travel15', name: '+15 Travel & Beach photos', listPrice: '$7.99', photos: 15, vibes: ['travel', 'beach'],
    pitch: '15 more photos in travel and beach scenes, from the same selfies. One-time.',
  },
}

export const PACK_IDS = Object.keys(PACKS)
export const SKU_KINDS = new Set([...PACK_IDS, ...Object.keys(ADDONS)])

export function packById(id) { return PACKS[id] || null }
export function addonById(id) { return ADDONS[id] || null }

/** The better of two pack ids (a second purchase never downgrades). */
export function strongerPack(a, b) {
  const pa = PACKS[a]; const pb = PACKS[b]
  if (!pa) return pb ? b : null
  if (!pb) return a
  return pb.rank > pa.rank ? b : a
}

/** Offer the add-on only when it adds something she doesn't already have. */
export function addonEligible(profile, addonId = 'travel15') {
  if (!profile?.pack) return false
  if (profile.pack === 'vip') return false
  return !(profile.addons || []).includes(addonId)
}
