import { railwayAdmin } from '@/lib/railwayClient'
import { requireSessionOwnership } from '@/lib/sessionOwnership'
import { denyResponse, guardRequest } from '@/lib/requestGuard'
import { buildDeviceCookie, checkFreeTrial, checkSessionTiming, getDeviceId, recordFreeTrial } from '@/lib/deviceTracking'
import { getUserCredits } from '@/lib/credits'
import { runPackJob, runPreviewJob, runRegeneration } from '@/lib/generation'
import { liveGenerationDeps } from '@/lib/generationDeps'
import { jobRunning, runJob } from '@/lib/jobRunner'
import { trackEvent, EVENTS } from '@/lib/analytics'

export const maxDuration = 300

/**
 * POST { sessionId, mode: 'preview' | 'pack' | 'regen', photoId? }
 *  preview: the free 4-photo preview, once per person (uid, device, device hash + IP)
 *  pack:    fills a paid session up to its pack size, one credit per photo
 *  regen:   one new take of one photo
 * preview and pack run in the background; the screen polls GET.
 */
export async function POST(request) {
  let body
  try { body = await request.json() } catch { return Response.json({ error: 'Invalid request' }, { status: 400 }) }
  const guard = await guardRequest(request, { operation: 'generate' })
  if (!guard.ok) return denyResponse(guard)

  const { sessionId, mode = 'preview', photoId } = body || {}
  if (!sessionId) return Response.json({ error: 'Missing session' }, { status: 400 })
  const db = railwayAdmin()
  const ownership = await requireSessionOwnership(request, db, sessionId, undefined, guard.user)
  if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
  const session = ownership.session
  const { deviceId, isNew } = getDeviceId(request)
  const headers = isNew ? { 'Set-Cookie': buildDeviceCookie(deviceId) } : undefined

  try {
    const credits = await getUserCredits(session.user_id, db)

    if (mode === 'regen') {
      const result = await runRegeneration({ db, deps: liveGenerationDeps(), session, photoId })
      if (!result.ok) return Response.json({ error: result.error, code: result.code }, { status: result.status, headers })
      return Response.json({ ok: true, photoId: result.photo.id }, { headers })
    }

    if (mode === 'pack') {
      if (!credits.pack) return Response.json({ error: 'Unlock a pack first', code: 'NO_PACK' }, { status: 402, headers })
      const job = runJob(`pack:${sessionId}`, () => runPackJob({ db, deps: liveGenerationDeps(), sessionId }))
      return Response.json({ started: job.started || job.running, mode }, { headers })
    }

    // Free preview.
    const timing = checkSessionTiming(session.created_at)
    if (!timing.ok) return Response.json({ error: timing.reason }, { status: 429, headers })
    if (jobRunning(`preview:${sessionId}`)) return Response.json({ started: true, mode }, { headers })
    const { data: existing } = await db.from('generated_photos').select('id').eq('session_id', sessionId).eq('is_preview', true)
    if ((existing || []).length) return Response.json({ started: false, done: true, mode }, { headers })

    const who = { uid: guard.user.uid, deviceId, deviceHash: guard.deviceHash, ip: guard.ip }
    if (!credits.pack) {
      const trial = await checkFreeTrial(who, db)
      if (!trial.allowed) {
        trackEvent(EVENTS.DEVICE_LIMITED, { sessionId, meta: { code: trial.code }, request })
        return Response.json({ error: trial.reason, code: trial.code }, { status: trial.code === 'TRIAL_CHECK_UNAVAILABLE' ? 503 : 429, headers })
      }
      // Recorded BEFORE generating, so parallel requests cannot get two free previews.
      await recordFreeTrial(who, db)
    }
    const release = credits.pack ? undefined : async () => { await db.from('device_limits').delete().eq('device_id', deviceId) }
    runJob(`preview:${sessionId}`, () => runPreviewJob({ db, deps: liveGenerationDeps({ releaseFreeTrial: release }), sessionId }))
    trackEvent(EVENTS.GENERATE_START, { userId: session.user_id, sessionId, meta: { mode }, request })
    return Response.json({ started: true, mode }, { headers })
  } catch (err) {
    console.error('Generate error:', err?.message || 'unknown')
    return Response.json({ error: 'We could not start your photos. Please try again.' }, { status: 500, headers })
  }
}

export async function GET(request) {
  const guard = await guardRequest(request, { operation: 'read' })
  if (!guard.ok) return denyResponse(guard)
  const sessionId = new URL(request.url).searchParams.get('sessionId')
  const db = railwayAdmin()
  const ownership = await requireSessionOwnership(request, db, sessionId, 'id, user_id, owner_token_hash, owner_expires_at', guard.user)
  if (!ownership.ok) return Response.json({ error: ownership.error }, { status: ownership.status })
  const { data: session } = await db.from('sessions').select('generation_status, generation_target').eq('id', sessionId).maybeSingle()
  const { data: photos } = await db.from('generated_photos').select('id').eq('session_id', sessionId)
  const running = jobRunning(`preview:${sessionId}`) || jobRunning(`pack:${sessionId}`)
  return Response.json({
    status: running ? 'running' : (session?.generation_status || 'pending'),
    count: (photos || []).length,
    target: session?.generation_target || 0,
  })
}
