/**
 * Build an identity description from the physical profile.
 * 
 * IMPORTANT: For PuLID models, DO NOT describe the face in detail —
 * the face embedding handles identity. Instead, describe body type,
 * build, hair, age range, and styling cues so the full scene is consistent.
 * Describing face features in the prompt can actually conflict with the
 * PuLID face embedding and reduce consistency.
 */
export function buildIdentityAnchor(p) {
  if (!p) return ''

  const parts = []

  // Age and build — important for body proportions in full/half-body shots
  if (p.age_appearance) parts.push(`Appears ${p.age_appearance}`)
  if (p.build) parts.push(`${p.build} build`)

  // Hair — visible in most shots, helps with consistency
  if (p.hair) parts.push(`${p.hair}`)

  // Skin tone — ensures lighting and color grading match
  if (p.skin_tone) parts.push(`${p.skin_tone} skin`)

  // Facial hair — visible distinguishing feature
  if (p.facial_hair && p.facial_hair !== 'none') parts.push(`${p.facial_hair}`)

  if (parts.length === 0) return ''

  return `Subject: ${parts.join(', ')}.`
}
