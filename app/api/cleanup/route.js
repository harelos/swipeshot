import { railwayAdmin } from '@/lib/railwayClient'
import { cronAuthorized, runCleanup } from '@/lib/cleanup'

export const dynamic = 'force-dynamic'

export async function GET(request) {
  const authorized = cronAuthorized(request.headers.get('authorization'))
  if (authorized === null) return Response.json({ error: 'Cleanup endpoint is not configured' }, { status: 503 })
  if (!authorized) return new Response('Unauthorized', { status: 401 })
  const result = await runCleanup(railwayAdmin(), { trigger: 'http' })
  const { errorList, ...summary } = result
  return Response.json(summary, { status: result.ok ? 200 : 500 })
}
