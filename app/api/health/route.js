import { railwayReadiness } from '@/lib/railwayConfig'
import { railwayHealthcheck } from '@/lib/railwayClient'
import { privateStorageHealthcheck } from '@/lib/privateStorage'

export async function GET() {
  const readiness = railwayReadiness()
  if (!readiness.ready) return Response.json({ ok: false, missing: readiness.missing }, { status: 503 })
  try {
    await railwayHealthcheck()
    await privateStorageHealthcheck()
    return Response.json({ ok: true, database: 'ready', privateStorage: 'ready' })
  } catch {
    return Response.json({ ok: false, error: 'Database or private storage unavailable' }, { status: 503 })
  }
}
