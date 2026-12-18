import { timingSafeEqual } from 'crypto'

/**
 * Privacy cleanup. Promise on the landing page: selfies are deleted within
 * 24 hours. Reference photos expire 23 hours after upload and this runs every
 * hour, so the worst case is 24 hours. A selfie older than 23 hours is deleted
 * even if its expiry column was changed by mistake.
 *
 * Generated photos follow their session: free previews 24 hours, purchased
 * packs 30 days (so the download link keeps working), then deleted.
 */
export const SELFIE_TTL_HOURS = 23
export const PAID_PHOTOS_TTL_DAYS = 30

export async function runCleanup(db, { now = new Date(), trigger = 'schedule', log = console } = {}) {
  const started = new Date()
  const nowIso = now.toISOString()
  const selfieCutoff = new Date(now.getTime() - SELFIE_TTL_HOURS * 3600 * 1000).toISOString()
  let deletedRefs = 0
  let deletedSessions = 0
  let deletedGenerated = 0
  const errors = []

  const deleteRefs = async (column, value) => {
    const { data, error } = await db.from('reference_photos').select('id, storage_path').lt(column, value)
    if (error) { errors.push(`select refs: ${error.message}`); return }
    for (const ref of data || []) {
      const removed = await db.storage.from('reference-photos').remove([ref.storage_path])
      if (removed.error) { errors.push(`remove ref: ${removed.error.message}`); continue }
      const del = await db.from('reference_photos').delete().eq('id', ref.id)
      if (del.error) { errors.push(`delete ref row: ${del.error.message}`); continue }
      deletedRefs += 1
    }
  }
  await deleteRefs('expires_at', nowIso)
  await deleteRefs('created_at', selfieCutoff)

  const { data: sessions, error: sessionsError } = await db.from('sessions').select('id').lt('expires_at', nowIso)
  if (sessionsError) errors.push(`select sessions: ${sessionsError.message}`)
  for (const session of sessions || []) {
    const { data: photos, error } = await db.from('generated_photos').select('storage_path').eq('session_id', session.id)
    if (error) { errors.push(`select photos: ${error.message}`); continue }
    const paths = (photos || []).map((p) => p.storage_path).filter((p) => p && p !== 'pending')
    if (paths.length) {
      const removed = await db.storage.from('generated-photos').remove(paths)
      if (removed.error) { errors.push(`remove photos: ${removed.error.message}`); continue }
    }
    const refs = await db.from('reference_photos').select('storage_path').eq('session_id', session.id)
    const refPaths = (refs.data || []).map((r) => r.storage_path).filter(Boolean)
    if (refPaths.length) await db.storage.from('reference-photos').remove(refPaths)
    const del = await db.from('sessions').delete().eq('id', session.id)
    if (del.error) { errors.push(`delete session: ${del.error.message}`); continue }
    deletedSessions += 1
    deletedGenerated += paths.length
    deletedRefs += refPaths.length
  }

  const run = {
    trigger,
    started_at: started.toISOString(),
    finished_at: new Date().toISOString(),
    deleted_refs: deletedRefs,
    deleted_sessions: deletedSessions,
    deleted_generated: deletedGenerated,
    errors: errors.length,
    error_sample: errors[0] ? errors[0].slice(0, 300) : null,
  }
  const logged = await db.from('cleanup_runs').insert(run)
  if (logged?.error) errors.push(`log run: ${logged.error.message}`)
  log.log?.(`[Cleanup] ${trigger}: ${deletedRefs} selfies, ${deletedSessions} sessions, ${deletedGenerated} generated photos deleted, ${errors.length} errors`)
  return { ok: errors.length === 0, ...run, errorList: errors }
}

/** true / false for a supplied header; null when CRON_SECRET is not set (fail closed). */
export function cronAuthorized(header, secret = process.env.CRON_SECRET) {
  if (!secret || secret.length < 16) return null
  const expected = Buffer.from(`Bearer ${secret}`)
  const supplied = Buffer.from(String(header || ''))
  return expected.length === supplied.length && timingSafeEqual(expected, supplied)
}
