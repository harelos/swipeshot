import { verifyApiRequest, checkIpRateLimit } from '@/lib/apiAuth'
import { getDeviceId, buildDeviceCookie, getClientIp, checkDeviceLimit, recordGeneration, verifyTurnstile, checkSessionTiming } from '@/lib/deviceTracking'
import { railwayAdmin } from '@/lib/railwayClient'
import { buildPrompt } from '@/lib/promptBuilder'
import { generateImage, buildNegativePrompt } from '@/lib/replicateClient'
import { generatePersonalizedScenes } from '@/lib/sceneGenerator'
import { addGenerationJob, getJobStatus } from '@/lib/jobQueue'
import { trackEvent, EVENTS } from '@/lib/analytics'
import { getUserCredits, canSpendCredits, deductCredits, getTierConfig } from '@/lib/credits'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { moderateImage } from '@/lib/imageModeration'
import fs from 'fs'
import path from 'path'

function logDebug(msg) {
  const logPath = path.join(process.cwd(), 'debug-log.txt')
  const timestamp = new Date().toISOString()
  fs.appendFileSync(logPath, `[${timestamp}] ${msg}\n`)
}

export const maxDuration = 300

export async function POST(request) {
  logDebug('=== GENERATE POST START ===')
  const auth = verifyApiRequest(request)
  if (!auth.ok) {
    logDebug(`AUTH FAILED: ${auth.error}`)
    return Response.json({ error: auth.error }, { status: auth.status })
  }

  // Layer 1: IP rate limiting (catch brute-force bots)
  const rateLimit = checkIpRateLimit(request, 'generate')
  if (!rateLimit.allowed) {
    logDebug('RATE LIMITED')
    return Response.json(
      { error: 'Too many requests. Please try again later.' },
      { status: 429, headers: { 'Retry-After': String(rateLimit.retryAfter) } }
    )
  }

  const sb = railwayAdmin()
  const ip = getClientIp(request)
  const { deviceId, isNew: isNewDevice } = getDeviceId(request)

  try {
    const { sessionId, turnstileToken, extra, revisionOf } = await request.json()
    if (!sessionId) return Response.json({ error: 'Missing session' }, { status: 400 })

    // Layer 2: Turnstile bot protection (invisible CAPTCHA)
    const turnstileOk = await verifyTurnstile(turnstileToken, ip)
    if (!turnstileOk) {
      logDebug('TURNSTILE FAILED')
      return Response.json({ error: 'Verification failed. Please refresh and try again.' }, { status: 403 })
    }

    const ownership = await requireSessionOwnership(request, sb, sessionId)
    if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
    const session = ownership.session

    // The session owner is authoritative. Never accept paid state or a user ID from the client.
    const userId = session.user_id

    if (revisionOf) {
      const { data: original } = await sb.from('generated_photos').select('id').eq('id', revisionOf).eq('session_id', sessionId).maybeSingle()
      if (!original) return Response.json({ error: 'Photo not found in this session' }, { status: 404 })
    }

    // Layer 3: Behavioral timing — catch bots that skip the UX flow
    const timing = checkSessionTiming(session.created_at)
    if (!timing.ok) {
      logDebug(`TIMING CHECK FAILED: ${timing.reason}`)
      return Response.json({ error: timing.reason }, { status: 429 })
    }

    // Get user's tier and credits info
    const userCredits = await getUserCredits(userId)
    const tierConfig = getTierConfig(userCredits.tier)
    const isPremium = userCredits.tier !== 'free'
    trackEvent(EVENTS.GENERATE_START, { userId, sessionId, meta: { isPremium }, request })
    logDebug(`Credits: tier=${userCredits.tier}, remaining=${userCredits.creditsRemaining}, speed=${tierConfig.renderingSpeed}`)

    // For paid users: check credits
    if (userCredits.tier !== 'free') {
      const photoCount = revisionOf ? 1 : tierConfig.maxPhotosPerSession
      const creditCheck = await canSpendCredits(userId, revisionOf ? 1 : photoCount)
      if (!creditCheck.allowed) {
        logDebug(`NO CREDITS: ${creditCheck.reason}`)
        return Response.json({ error: creditCheck.reason, code: 'NO_CREDITS' }, { status: 429 })
      }
    }

    // Layer 4: Device-level free-tier abuse prevention
    if (!isPremium) {
      const deviceCheck = await checkDeviceLimit(deviceId, ip, false, sb)
      if (!deviceCheck.allowed) {
        logDebug(`DEVICE LIMITED: ${deviceCheck.reason}`)
        return Response.json({ error: deviceCheck.reason, code: 'DEVICE_LIMITED' }, { status: 429 })
      }
    }

    const { data: refPhotos } = await sb
      .from('reference_photos').select('storage_path').eq('session_id', sessionId)
    if (!refPhotos?.length) {
      logDebug(`NO REFERENCE PHOTOS for session ${sessionId}`)
      return Response.json({ error: 'No reference photos' }, { status: 400 })
    }

    const photoUrls = []
    for (const ref of refPhotos) {
      const { data: u } = await sb.storage.from('reference-photos').createSignedUrl(ref.storage_path, 3600)
      if (u?.signedUrl) photoUrls.push(u.signedUrl)
    }
    if (!photoUrls.length) return Response.json({ error: 'Failed to generate signed URLs' }, { status: 500 })

    await sb.from('sessions').update({ status: 'generating' }).eq('id', sessionId)

    // Record this generation for device tracking (only for free users)
    if (!isPremium) {
      await recordGeneration(deviceId, ip, sb)
    }

    const payload = {
      sessionId, userId, isPremium: userCredits.tier !== 'free',
      tier: userCredits.tier,
      renderingSpeed: tierConfig.renderingSpeed,
      watermark: tierConfig.watermark,
      photoUrls,
      physicalProfile: session.physical_profile,
      personalityProfile: session.personality_profile,
      revisionOf: revisionOf || null,
    }

    // Deduct credits for paid users before starting generation
    if (userCredits.tier !== 'free') {
      const photoCount = revisionOf ? 1 : tierConfig.maxPhotosPerSession
      await deductCredits(userId, revisionOf ? 1 : photoCount, revisionOf ? 'revision' : 'generation', sessionId)
    }

    const { id: jobId, mock } = await addGenerationJob(payload)

    const responseHeaders = {}
    // Set device cookie on response if new device
    if (isNewDevice) {
      responseHeaders['Set-Cookie'] = buildDeviceCookie(deviceId)
    }

    logDebug(`Starting pipeline: ${photoUrls.length} ref photos, tier=${userCredits.tier}`)

    if (mock) {
      // No Redis — run inline (dev/simple deploy)
      const photos = await runGenerationPipeline(payload, sb)
      await sb.from('sessions').update({ status: 'complete' }).eq('id', sessionId)
      logDebug(`Pipeline complete: ${photos.length} photos generated`)
      trackEvent(EVENTS.GENERATE_COMPLETE, { userId, sessionId, meta: { photoCount: photos.length, isPremium } })
      return Response.json({ photos, count: photos.length, done: true }, { headers: responseHeaders })
    }

    return Response.json({ jobId, done: false }, { headers: responseHeaders })
  } catch (err) {
    console.error('Generate POST error:', err)
    logDebug(`GENERATE ERROR: ${err.message}`)
    trackEvent(EVENTS.GENERATE_FAIL, { meta: { error: err.message } })
    return Response.json({ error: err.message }, { status: 500 })
  }
}

export async function GET(request) {
  const { searchParams } = new URL(request.url)
  const jobId = searchParams.get('jobId')
  const sessionId = searchParams.get('sessionId')
  const sb = railwayAdmin()
  const ownership = await requireSessionOwnership(request, sb, sessionId, 'id, user_id, owner_token_hash, owner_expires_at')
  if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })

  if (!jobId || jobId.startsWith('mock-') || jobId.startsWith('inline-')) {
    const { data: photos } = await sb
      .from('generated_photos').select('*').eq('session_id', sessionId)
    const visiblePhotos = (photos || []).filter((photo) => !photo.is_locked)
    const withUrls = await Promise.all(visiblePhotos.map(async p => {
      let url = null
      if (p.storage_path && p.storage_path !== '' && p.storage_path !== 'pending') {
        const { data: u } = await sb.storage.from('generated-photos').createSignedUrl(p.storage_path, 3600)
        url = u?.signedUrl || null
      }
      if (!url && p.replicate_url) url = p.replicate_url
      return { ...p, url }
    }))
    const displayable = withUrls.filter(p => p.url)
    return Response.json({ status: 'completed', photos: displayable })
  }

  const status = await getJobStatus(jobId)
  return Response.json(status)
}

export async function runGenerationPipeline(payload, sb) {
  const { sessionId, userId, isPremium, tier, renderingSpeed, watermark, photoUrls, physicalProfile, personalityProfile, revisionOf } = payload
  const primaryFaceUrl = photoUrls[0]
  const additionalFaceUrls = photoUrls.slice(1)
  const shouldWatermark = watermark !== undefined ? watermark : !isPremium
  console.log(`[Generation] Using ${photoUrls.length} reference photo(s). Tier: ${tier || 'free'}. RenderingSpeed: ${renderingSpeed || 'Default'}`)

  // Revision: regenerate 1 photo with a new seed for the same scene
  if (revisionOf) {
    console.log(`[Generation] Revision of photo ${revisionOf}`)
    const { data: original } = await sb.from('generated_photos').select('*').eq('id', revisionOf).single()
    if (!original) throw new Error('Original photo not found for revision')

    const sceneText = original.scene_text || 'Candid lifestyle photograph'
    const prompt = buildPrompt(physicalProfile, personalityProfile, { sceneText, tier: tier || 'free' })
    const negPrompt = buildNegativePrompt()

    const result = await generateImage(primaryFaceUrl, additionalFaceUrls, prompt, negPrompt, {
      isPremium, seed: Math.floor(Math.random() * 2147483647), renderingSpeed,
    })

    if (!result?.buffer) throw new Error('Revision generation failed')

    const moderation = await moderateImage(result.buffer)
    if (!moderation.allowed) throw new Error(moderation.reason)

    const safeUserId = userId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)
    const safeSessionId = sessionId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)
    const fileName = `${safeUserId}/${safeSessionId}/${Date.now()}-rev.webp`

    await sb.storage.from('generated-photos').upload(fileName, result.buffer, { contentType: 'image/webp' })

    // Try full insert with revision columns, fall back without them
    let rec = null
    const { data: fullRec, error: fullErr } = await sb.from('generated_photos').insert({
      session_id: sessionId, user_id: userId, storage_path: fileName,
      scene_type: 'personalized', camera_profile: 'personalized',
      is_watermarked: shouldWatermark, is_locked: false,
      replicate_url: result.url,
      revision_of: revisionOf,
      revision_number: 1,
    }).select().single()

    if (fullErr) {
      logDebug(`Revision DB ERROR (full insert): ${fullErr.message} — retrying without extra columns`)
      // Fallback: insert without columns that may not exist
      const { data: basicRec } = await sb.from('generated_photos').insert({
        session_id: sessionId, user_id: userId, storage_path: fileName,
        scene_type: 'personalized', camera_profile: 'personalized',
        is_watermarked: shouldWatermark, is_locked: false,
      }).select().single()
      rec = basicRec
    } else {
      rec = fullRec
    }

    return rec ? [rec] : []
  }

  console.log('[SceneGenerator] Crafting personalized scenes...')
  const tierConfig = tier ? (await import('@/lib/credits')).getTierConfig(tier) : null
  const count = tierConfig ? tierConfig.maxPhotosPerSession : (isPremium ? 12 : 1)
  const personalizedScenes = await generatePersonalizedScenes(personalityProfile, count)
  console.log(`[SceneGenerator] Generated ${personalizedScenes.length} scenes`)

  const negPrompt = buildNegativePrompt()
  const results = []

  // Sequential to avoid Replicate rate limits
  for (let i = 0; i < personalizedScenes.length; i++) {
    try {
      const sceneText = personalizedScenes[i]
      const prompt = buildPrompt(physicalProfile, personalityProfile, { sceneText, tier: tier || 'free' })
      logDebug(`Photo ${i} PROMPT: ${prompt.substring(0, 300)}...`)
      console.log(`[Replicate] Starting generation ${i + 1}/${personalizedScenes.length}...`)

      // generateImage now returns { url, buffer } instead of base64 string
      const result = await generateImage(
        primaryFaceUrl,
        additionalFaceUrls,
        prompt,
        negPrompt,
        { isPremium, seed: Math.floor(Math.random() * 2147483647), renderingSpeed }
      )

      if (!result || !result.buffer) {
        logDebug(`Photo ${i} ERROR: No image data returned from Replicate`)
        console.error(`[Generation] Photo ${i}: No image data returned`)

        // Fallback: if we got a URL but buffer failed, save the URL directly
        if (result?.url) {
          logDebug(`Photo ${i} FALLBACK: Saving Replicate URL directly`)
          const { data: rec, error: dbError } = await sb.from('generated_photos').insert({
            session_id: sessionId, user_id: userId, storage_path: '',
            scene_type: 'personalized', camera_profile: 'personalized',
            is_watermarked: shouldWatermark, is_locked: shouldWatermark && i >= 2,
            replicate_url: result.url,
          }).select().single()
          if (!dbError && rec) results.push(rec)
        }
        continue
      }

      const moderation = await moderateImage(result.buffer)
      if (!moderation.allowed) {
        logDebug(`Photo ${i} MODERATION BLOCK: ${moderation.reason}`)
        continue
      }

      logDebug(`Photo ${i} got image buffer, size: ${result.buffer.length} bytes`)

      // Sanitize path components
      const safeUserId = userId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)
      const safeSessionId = sessionId.replace(/[^a-zA-Z0-9_\-]/g, '_').slice(0, 64)
      const fileName = `${safeUserId}/${safeSessionId}/${Date.now()}-${i}.webp`

      // Upload binary buffer directly (no base64 conversion)
      const { error: uploadError } = await sb.storage.from('generated-photos').upload(
        fileName, result.buffer, { contentType: 'image/webp' }
      )

      let storagePath = fileName
      if (uploadError) {
        logDebug(`Photo ${i} UPLOAD ERROR: ${uploadError.message}`)
        console.error(`[Generation] Photo ${i} upload failed:`, uploadError.message)
        storagePath = '' // Will use replicate_url fallback
      }

      const { data: rec, error: dbError } = await sb.from('generated_photos').insert({
        session_id: sessionId, user_id: userId, storage_path: storagePath,
        scene_type: 'personalized', camera_profile: 'personalized',
        is_watermarked: shouldWatermark, is_locked: shouldWatermark && i >= 2,
        replicate_url: result.url, // Always store the Replicate URL as fallback
      }).select().single()

      if (dbError) {
        logDebug(`Photo ${i} DB ERROR: ${dbError.message}`)
        console.error(`[Generation] Photo ${i} DB insert failed:`, dbError.message)

        // Last resort: try insert without replicate_url column (might not exist in schema)
        const { data: rec2, error: dbError2 } = await sb.from('generated_photos').insert({
          session_id: sessionId, user_id: userId, storage_path: storagePath || 'pending',
          scene_type: 'personalized', camera_profile: 'personalized',
          is_watermarked: shouldWatermark, is_locked: shouldWatermark && i >= 2,
        }).select().single()

        if (!dbError2 && rec2) {
          logDebug(`Photo ${i} SUCCESS (without replicate_url column): ${fileName}`)
          // Store the URL on the record object for the API response
          rec2._replicateUrl = result.url
          results.push(rec2)
        } else {
          logDebug(`Photo ${i} DB ERROR (retry): ${dbError2?.message}`)
        }
        continue
      }

      logDebug(`Photo ${i} SUCCESS: ${fileName}`)
      console.log(`[Generation] Photo ${i + 1} complete: ${fileName}`)
      results.push(rec)

      // Delay between generations to respect rate limits
      if (i < personalizedScenes.length - 1) {
        await new Promise(r => setTimeout(r, 1500))
      }
    } catch (err) {
      logDebug(`Photo ${i} CRITICAL failure: ${err.message}\n${err.stack}`)
      console.error(`[Generation] Photo ${i} CRITICAL:`, err)
    }
  }

  console.log(`[Generation] Pipeline complete. ${results.length}/${personalizedScenes.length} photos successful.`)
  return results
}
