/**
 * Photo generation: the free preview (4 photos, 1 shown) and paid pack runs.
 * Every outside call (image model, upscaler, moderation, identity, storage
 * format) comes in through `deps`, so the money rules are testable without
 * spending anything.
 */
import { randomBytes } from 'crypto'
import { scenePlan, subjectPhrase, vibesForPack } from './vibes.js'
import { adjustCredits, getTierConfig, getUserCredits, spendCredit } from './credits.js'
import { FREE_PREVIEW, PACKS } from './packs.js'
import { buildIdentityAnchor } from './identityAnchor.js'
import { pool } from './jobRunner.js'

const safe = (v) => String(v).replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64)

export function buildScenePrompt({ sceneText, shootProfile, physicalProfile, pack }) {
  return [sceneText, subjectPhrase(shootProfile), buildIdentityAnchor(physicalProfile), getTierConfig(pack || 'free').promptSuffix].filter(Boolean).join(' ')
}

async function referenceInputs(db, sessionId) {
  const { data: refs } = await db.from('reference_photos').select('storage_path').eq('session_id', sessionId)
  const urls = []
  for (const ref of refs || []) {
    const { data } = await db.storage.from('reference-photos').createSignedUrl(ref.storage_path, 3600)
    if (data?.signedUrl) urls.push(data.signedUrl)
  }
  return { urls, firstPath: refs?.[0]?.storage_path || null }
}

async function setStatus(db, sessionId, fields) {
  await db.from('sessions').update(fields).eq('id', sessionId)
}

async function makePhoto({ db, deps, session, item, pack, refs, physicalProfile, flags }) {
  const tier = getTierConfig(pack || 'free')
  const prompt = buildScenePrompt({ sceneText: item.sceneText, shootProfile: session.personality_profile, physicalProfile, pack })
  let result
  try {
    result = await deps.generateImage(refs.urls[0], refs.urls.slice(1), prompt, '', { seed: Math.floor(Math.random() * 2147483647), renderingSpeed: tier.renderingSpeed })
  } catch { return null }
  if (!result?.buffer) return null
  let buffer = result.buffer
  if (tier.upscale && deps.upscaleImage) {
    const up = await deps.upscaleImage(result.url)
    if (up?.buffer) buffer = up.buffer
  }
  const moderation = await deps.moderateImage(buffer)
  if (!moderation?.allowed) return null
  const webp = deps.toWebp ? await deps.toWebp(buffer) : buffer
  const key = `${safe(session.user_id)}/${safe(session.id)}/${Date.now()}-${randomBytes(4).toString('hex')}.webp`
  const stored = await db.storage.from('generated-photos').upload(key, webp, { contentType: 'image/webp' })
  if (stored.error) return null
  const { data: rec, error } = await db.from('generated_photos').insert({
    session_id: session.id,
    user_id: session.user_id,
    storage_path: key,
    scene_type: item.vibe,
    camera_profile: '35mm_candid',
    scene_text: item.sceneText,
    vibe: item.vibe,
    is_watermarked: Boolean(flags.watermarked),
    is_locked: Boolean(flags.locked),
    is_preview: Boolean(flags.preview),
    revision_of: flags.revisionOf || null,
    revision_number: flags.revisionOf ? 1 : 0,
  }).select().single()
  if (error) {
    await db.storage.from('generated-photos').remove([key])
    return null
  }
  return rec
}

async function ensurePhysical(db, deps, session, refs) {
  if (session.physical_profile || !refs.firstPath || !deps.extractIdentity || !deps.readReference) return session.physical_profile || null
  const buffer = await deps.readReference(refs.firstPath)
  const physical = buffer ? await deps.extractIdentity(buffer) : null
  if (physical) await db.from('sessions').update({ physical_profile: physical }).eq('id', session.id)
  return physical
}

/** Free preview: 4 photos across her 3 vibes; the first good one is shown, 3 stay blurred. */
export async function runPreviewJob({ db, deps, sessionId }) {
  const { data: session } = await db.from('sessions').select('*').eq('id', sessionId).maybeSingle()
  if (!session) return { status: 'missing' }
  const { data: existing } = await db.from('generated_photos').select('id').eq('session_id', sessionId).eq('is_preview', true)
  if ((existing || []).length) return { status: 'complete', count: existing.length }

  await setStatus(db, sessionId, { generation_status: 'running', generation_target: FREE_PREVIEW.photos, status: 'generating' })
  const refs = await referenceInputs(db, sessionId)
  if (!refs.urls.length) {
    await setStatus(db, sessionId, { generation_status: 'failed', status: 'failed' })
    await deps.releaseFreeTrial?.()
    return { status: 'failed', reason: 'no_references' }
  }
  const physical = await ensurePhysical(db, deps, session, refs)
  const vibes = session.personality_profile?.vibes || []
  const plan = scenePlan(vibes.length ? vibes : ['golden_hour', 'coffee_city', 'travel'], FREE_PREVIEW.photos)
  const made = (await pool(plan, 2, (item) => makePhoto({ db, deps, session, item, pack: null, refs, physicalProfile: physical, flags: { preview: true, locked: true, watermarked: true } }))).filter(Boolean)

  let rank = 0
  for (const rec of made) {
    rank += 1
    await db.from('generated_photos').update({ preview_rank: rank, is_locked: rank > FREE_PREVIEW.revealed }).eq('id', rec.id)
  }
  if (!made.length) {
    await setStatus(db, sessionId, { generation_status: 'failed', status: 'failed' })
    await deps.releaseFreeTrial?.()
    return { status: 'failed', reason: 'no_photos' }
  }
  await setStatus(db, sessionId, { generation_status: 'complete', status: 'complete' })
  return { status: 'complete', count: made.length }
}

/**
 * Paid run: fills the session up to its generation_target. One credit is
 * spent BEFORE each photo and refunded if that photo fails, so a failure never
 * costs her a photo and a crash never gives one away.
 */
export async function runPackJob({ db, deps, sessionId, concurrency = 3 }) {
  const { data: session } = await db.from('sessions').select('*').eq('id', sessionId).maybeSingle()
  if (!session) return { status: 'missing' }
  const credits = await getUserCredits(session.user_id, db)
  const pack = credits.pack
  if (!pack) return { status: 'no_pack' }
  const { data: have } = await db.from('generated_photos').select('id').eq('session_id', sessionId)
  const count = (have || []).length
  const target = session.generation_target || PACKS[pack].photos
  const todo = Math.max(0, Math.min(target - count, credits.credits))
  if (!todo) {
    await setStatus(db, sessionId, { generation_status: 'complete', status: 'complete' })
    return { status: 'complete', made: 0 }
  }

  await setStatus(db, sessionId, { generation_status: 'running', status: 'generating' })
  const refs = await referenceInputs(db, sessionId)
  if (!refs.urls.length) {
    await setStatus(db, sessionId, { generation_status: 'need_selfies' })
    return { status: 'need_selfies' }
  }
  const physical = await ensurePhysical(db, deps, session, refs)
  const packVibes = vibesForPack(session.personality_profile?.vibes, PACKS[pack].vibeCount)
  const addonFrom = session.addon_from ?? null
  const items = Array.from({ length: todo }, (_, i) => {
    const index = count + i
    if (addonFrom !== null && index >= addonFrom) return scenePlan(['travel', 'beach'], 1, index - addonFrom)[0]
    return scenePlan(packVibes, 1, index)[0]
  })

  let made = 0
  await pool(items, concurrency, async (item) => {
    const balance = await spendCredit(db, { profileId: session.user_id, sessionId, reason: 'generation' })
    if (balance === null) return null
    const rec = await makePhoto({ db, deps, session, item, pack, refs, physicalProfile: physical, flags: {} })
    if (!rec) {
      await adjustCredits(db, { profileId: session.user_id, amount: 1, reason: 'generation_failed_refund', sessionId })
      return null
    }
    made += 1
    return rec
  })
  await setStatus(db, sessionId, { generation_status: 'complete', status: 'complete' })
  return { status: 'complete', made }
}

/** One new take of one photo. Studio VIP: free for 7 days (fair use); otherwise 1 credit. */
export async function runRegeneration({ db, deps, session, photoId, now = new Date() }) {
  const { data: original } = await db.from('generated_photos').select('*').eq('id', photoId).eq('session_id', session.id).maybeSingle()
  if (!original) return { ok: false, status: 404, error: 'Photo not found in this session' }
  const credits = await getUserCredits(session.user_id, db)
  const vipWindow = credits.pack === 'vip' && credits.regenUntil && new Date(credits.regenUntil) > now
  if (vipWindow) {
    const since = new Date(now.getTime() - 86400000).toISOString()
    const { data: recent } = await db.from('generated_photos').select('id').eq('user_id', session.user_id).eq('revision_number', 1).gt('created_at', since)
    if ((recent || []).length >= PACKS.vip.regenFairUsePerDay) return { ok: false, status: 429, code: 'FAIR_USE', error: 'You reached today\'s regeneration limit. It resets within 24 hours.' }
  } else if (!credits.pack || credits.credits <= 0) {
    return { ok: false, status: 402, code: 'NO_CREDITS', error: 'Regenerations are part of a pack.' }
  }
  const refs = await referenceInputs(db, session.id)
  if (!refs.urls.length) return { ok: false, status: 409, code: 'NEED_SELFIES', error: 'Your selfies were deleted after 24 hours for privacy. Add them again to keep regenerating.' }
  if (!vipWindow) {
    const balance = await spendCredit(db, { profileId: session.user_id, sessionId: session.id, reason: 'regeneration' })
    if (balance === null) return { ok: false, status: 402, code: 'NO_CREDITS', error: 'No photo credits left.' }
  }
  const rec = await makePhoto({ db, deps, session, item: { vibe: original.vibe || original.scene_type, sceneText: original.scene_text }, pack: credits.pack, refs, physicalProfile: session.physical_profile, flags: { revisionOf: original.id } })
  if (!rec) {
    if (!vipWindow) await adjustCredits(db, { profileId: session.user_id, amount: 1, reason: 'regeneration_failed_refund', sessionId: session.id })
    return { ok: false, status: 502, error: 'That take did not work. Nothing was charged. Try again.' }
  }
  return { ok: true, photo: rec }
}
