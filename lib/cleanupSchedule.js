import { runCleanup } from './cleanup.js'

const HOUR = 60 * 60 * 1000

/**
 * Runs the privacy cleanup inside the server process every hour (Railway has
 * no Vercel cron, so the old vercel.json schedule never ran there). Also
 * reachable as GET /api/cleanup with CRON_SECRET for an outside scheduler.
 */
export function startCleanupSchedule({ intervalMs = HOUR, firstRunMs = 60 * 1000 } = {}) {
  if (globalThis.__pmCleanupStarted) return false
  if (!process.env.DATABASE_URL || !process.env.PRIVATE_IMAGE_STORAGE_PATH) {
    console.warn('[Cleanup] not scheduled: database or private storage not configured')
    return false
  }
  globalThis.__pmCleanupStarted = true
  const tick = async () => {
    try {
      const { railwayAdmin } = await import('./railwayClient.js')
      await runCleanup(railwayAdmin(), { trigger: 'schedule' })
    } catch (error) {
      console.error('[Cleanup] scheduled run failed:', error.message)
    }
  }
  setTimeout(tick, firstRunMs).unref?.()
  setInterval(tick, intervalMs).unref?.()
  return true
}
