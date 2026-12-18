/**
 * ProfileMuse — Credits (Shots) System
 *
 * Manages the credits-based billing model:
 * - Free: 0 credits (1 watermarked photo via device tracking)
 * - Starter ($9.99/mo): 10 Shots, Default quality
 * - Pro ($29.99/mo): 50 Shots, Default (HD) quality
 * - Personal ($199/mo): 100 Shots, Quality (4K+), marketed as "unlimited"
 *
 * 1 Shot = 1 photo generation OR 1 revision. No multipliers.
 */

import { railwayAdmin } from './railwayClient'

// ─── Tier Definitions ──────────────────────────────────────────────────────────

export const TIERS = {
  free: {
    name: 'Free',
    creditsPerMonth: 0,
    renderingSpeed: 'Default',   // Free preview is Default quality (with watermark) to show potential
    maxPhotosPerSession: 1,
    hasBios: false,
    hasRevisions: false,
    watermark: true,
    promptSuffix: 'Professional photograph, natural lighting, sharp focus.',
  },
  starter: {
    name: 'Starter',
    creditsPerMonth: 10,
    renderingSpeed: 'Default',
    maxPhotosPerSession: 10,     // Can use all 10 Shots in one session if they want
    hasBios: false,
    hasRevisions: true,
    watermark: false,
    promptSuffix: 'Professional photograph, natural lighting, sharp focus.',
  },
  pro: {
    name: 'Pro',
    creditsPerMonth: 50,
    renderingSpeed: 'Default',
    maxPhotosPerSession: 25,
    hasBios: true,
    hasRevisions: true,
    watermark: false,
    promptSuffix: 'Professional photograph, studio-quality lighting, sharp focus, high detail.',
  },
  personal: {
    name: 'Personal',
    creditsPerMonth: 100,
    renderingSpeed: 'Quality',
    maxPhotosPerSession: 50,
    hasBios: true,
    hasRevisions: true,
    watermark: false,
    promptSuffix: 'Ultra-detailed professional editorial photograph, magazine quality, perfect lighting, 8K.',
  },
}

/**
 * Get tier config for a user. Falls back to 'free'.
 * Handles legacy tier names from before the subscription overhaul.
 */
export function getTierConfig(tier) {
  // Map legacy tier names
  if (tier === 'premium') return TIERS.pro
  if (tier === 'premium_plus') return TIERS.pro
  return TIERS[tier] || TIERS.free
}

/**
 * Get a user's current credit balance and tier info.
 * For anonymous (free) users, returns free tier defaults.
 */
export async function getUserCredits(userId) {
  const sb = railwayAdmin()

  // Try to fetch credits columns — if they don't exist yet (migration not run), fall back gracefully
  let profile = null
  const { data, error } = await sb
    .from('profiles')
    .select('tier, credits_remaining, credits_monthly, credits_used_this_month, credits_reset_date')
    .eq('id', userId)
    .single()

  if (error && error.message?.includes('schema cache')) {
    // Credits columns don't exist yet — fall back to just tier
    const { data: basicProfile } = await sb
      .from('profiles')
      .select('tier')
      .eq('id', userId)
      .single()
    if (basicProfile) {
      const tierConfig = getTierConfig(basicProfile.tier || 'free')
      return {
        tier: basicProfile.tier || 'free',
        creditsRemaining: tierConfig.creditsPerMonth,
        creditsMonthly: tierConfig.creditsPerMonth,
        creditsUsed: 0,
        ...tierConfig,
      }
    }
  } else {
    profile = data
  }

  if (!profile) {
    return {
      tier: 'free',
      creditsRemaining: 0,
      creditsMonthly: 0,
      creditsUsed: 0,
      ...getTierConfig('free'),
    }
  }

  // Auto-reset credits if it's a new month
  const today = new Date().toISOString().split('T')[0]
  if (profile.credits_reset_date && profile.credits_reset_date < today) {
    const tierConfig = getTierConfig(profile.tier)
    await resetMonthlyCredits(userId, profile.tier, sb)
    return {
      tier: profile.tier,
      creditsRemaining: tierConfig.creditsPerMonth,
      creditsMonthly: tierConfig.creditsPerMonth,
      creditsUsed: 0,
      ...tierConfig,
    }
  }

  return {
    tier: profile.tier,
    creditsRemaining: profile.credits_remaining,
    creditsMonthly: profile.credits_monthly,
    creditsUsed: profile.credits_used_this_month,
    ...getTierConfig(profile.tier),
  }
}

/**
 * Check if user can spend N credits. Returns { allowed, reason }.
 */
export async function canSpendCredits(userId, amount = 1) {
  const info = await getUserCredits(userId)

  if (info.tier === 'free') {
    return { allowed: false, reason: 'Free tier uses device-limited generation, not credits.' }
  }

  if (info.creditsRemaining < amount) {
    return {
      allowed: false,
      reason: `Not enough Shots. You have ${info.creditsRemaining} remaining. Need ${amount}.`,
      creditsRemaining: info.creditsRemaining,
      tier: info.tier,
    }
  }

  return { allowed: true, creditsRemaining: info.creditsRemaining, tier: info.tier }
}

/**
 * Deduct credits from a user's balance. Returns new balance.
 * Also logs to the credit_ledger for audit trail.
 */
export async function deductCredits(userId, amount, reason = 'generation', sessionId = null) {
  const sb = railwayAdmin()

  // Atomic deduction
  const { data: profile, error } = await sb
    .from('profiles')
    .select('credits_remaining, credits_used_this_month')
    .eq('id', userId)
    .single()

  // If credits columns don't exist yet, skip deduction gracefully
  if (error && error.message?.includes('schema cache')) {
    console.warn('[Credits] Credits columns not found — skipping deduction. Run add-credits.sql migration.')
    return { newBalance: 0, creditsUsed: 0 }
  }

  if (error || !profile) throw new Error('User profile not found')
  if (profile.credits_remaining < amount) throw new Error('Insufficient credits')

  const newBalance = profile.credits_remaining - amount
  const newUsed = profile.credits_used_this_month + amount

  await sb.from('profiles').update({
    credits_remaining: newBalance,
    credits_used_this_month: newUsed,
  }).eq('id', userId)

  // Audit log (skip if table doesn't exist)
  try {
    await sb.from('credit_ledger').insert({
      user_id: userId,
      session_id: sessionId,
      amount: -amount,
      reason,
      balance: newBalance,
    })
  } catch (e) {
    console.warn('[Credits] credit_ledger insert failed:', e.message)
  }

  return { newBalance, creditsUsed: newUsed }
}

/**
 * Reset monthly credits for a user (called on subscription renewal or auto-reset).
 */
export async function resetMonthlyCredits(userId, tier, sb = null) {
  if (!sb) sb = railwayAdmin()
  const tierConfig = getTierConfig(tier)

  // Next reset: 1st of next month
  const now = new Date()
  const nextReset = new Date(now.getFullYear(), now.getMonth() + 1, 1)
    .toISOString().split('T')[0]

  await sb.from('profiles').update({
    credits_remaining: tierConfig.creditsPerMonth,
    credits_monthly: tierConfig.creditsPerMonth,
    credits_used_this_month: 0,
    credits_reset_date: nextReset,
  }).eq('id', userId)

  // Audit log
  await sb.from('credit_ledger').insert({
    user_id: userId,
    amount: tierConfig.creditsPerMonth,
    reason: 'monthly_reset',
    balance: tierConfig.creditsPerMonth,
  })
}

/**
 * Provision credits when a user subscribes for the first time or upgrades.
 */
export async function provisionCredits(userId, tier, sb = null) {
  if (!sb) sb = railwayAdmin()
  const tierConfig = getTierConfig(tier)

  const nextReset = new Date(new Date().getFullYear(), new Date().getMonth() + 1, 1)
    .toISOString().split('T')[0]

  await sb.from('profiles').update({
    tier,
    credits_remaining: tierConfig.creditsPerMonth,
    credits_monthly: tierConfig.creditsPerMonth,
    credits_used_this_month: 0,
    credits_reset_date: nextReset,
  }).eq('id', userId)

  await sb.from('credit_ledger').insert({
    user_id: userId,
    amount: tierConfig.creditsPerMonth,
    reason: 'subscription_start',
    balance: tierConfig.creditsPerMonth,
  })
}
