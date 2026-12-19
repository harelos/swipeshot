import { railwayReadiness } from '@/lib/railwayConfig'
import { railwayAdmin, railwayHealthcheck } from '@/lib/railwayClient'
import { privateStorageHealthcheck } from '@/lib/privateStorage'

export const dynamic = 'force-dynamic'

// The Android offline screen (served from https://localhost inside the app) polls this.
const CORS = { 'Access-Control-Allow-Origin': 'https://localhost', 'Cache-Control': 'no-store' }

export async function GET() {
  const readiness = railwayReadiness()
  if (!readiness.ready) return Response.json({ ok: false, missing: readiness.missing }, { status: 503, headers: CORS })
  try {
    await railwayHealthcheck()
    await privateStorageHealthcheck()
    const { data } = await railwayAdmin().from('cleanup_runs').select('started_at, errors').order('started_at', { ascending: false })
    const last = data?.[0] || null
    return Response.json({ ok: true, database: 'ready', privateStorage: 'ready', lastCleanupAt: last?.started_at || null, lastCleanupErrors: last?.errors ?? null, lastRefundCheck: globalThis.__pmVoidedLast || null }, { headers: CORS })
  } catch {
    return Response.json({ ok: false, error: 'Database or private storage unavailable' }, { status: 503, headers: CORS })
  }
}
