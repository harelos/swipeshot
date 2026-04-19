import { buildIdentityAnchor } from './identityAnchor.js'
import { getTierConfig } from './credits.js'

/**
 * Build a prompt for Ideogram Character model.
 *
 * Ideogram handles face identity via the character_reference_image parameter.
 * The prompt describes the scene, clothing, and body context.
 * Do NOT describe face features — Ideogram preserves them from the reference.
 *
 * Quality suffix varies by tier:
 * - free/starter: Standard quality line
 * - pro: HD quality line
 * - personal: 8K editorial quality line
 */
export function buildPrompt(physicalProfile, personalityProfile, sceneConfig) {
  const identity = buildIdentityAnchor(physicalProfile)
  const tier = sceneConfig.tier || 'free'
  const tierConfig = getTierConfig(tier)

  const parts = [
    sceneConfig.sceneText,
    identity,
    tierConfig.promptSuffix,
  ]

  return parts.filter(Boolean).join(' ')
}
