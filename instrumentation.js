export async function register() {
  // The if-block (not an early return) lets Next drop this import from the edge build.
  if (process.env.NEXT_RUNTIME === 'nodejs') {
    const { startCleanupSchedule } = await import('./lib/cleanupSchedule.js')
    startCleanupSchedule()
    const { startVoidedSchedule } = await import('./lib/voidedPurchases.js')
    startVoidedSchedule()
  }
}
