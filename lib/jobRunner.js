/**
 * In-process background jobs (Railway runs one long-lived Node server).
 * One job per key at a time; a second start for the same key is a no-op.
 */
const jobs = globalThis.__pmJobs || (globalThis.__pmJobs = new Map())

export function runJob(key, fn) {
  const running = jobs.get(key)
  if (running) {
    // A request that arrives mid-run (e.g. the add-on bought while the pack is
    // still being made) runs once more after the current pass, so new work
    // is never dropped.
    running.again = fn
    return { started: false, running: true, queued: true }
  }
  const entry = { again: null, promise: null }
  entry.promise = (async () => {
    let next = fn
    while (next) {
      entry.again = null
      try { await next() } catch (error) { console.error(`[Job ${key}] failed:`, error?.message || 'unknown') }
      next = entry.again
    }
  })().finally(() => jobs.delete(key))
  jobs.set(key, entry)
  return { started: true, promise: entry.promise }
}

export function jobRunning(key) { return jobs.has(key) }

/** Runs tasks with a small concurrency limit. */
export async function pool(items, limit, worker) {
  const results = new Array(items.length)
  let next = 0
  const lanes = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const i = next++
      results[i] = await worker(items[i], i)
    }
  })
  await Promise.all(lanes)
  return results
}
