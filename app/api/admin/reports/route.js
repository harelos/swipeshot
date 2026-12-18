import { railwayAdmin } from '@/lib/railwayClient'
import { firebaseIdentityFromRequest } from '@/lib/railwayIdentity'

async function verifyAdmin(request) {
  const identity = await firebaseIdentityFromRequest(request)
  return identity?.admin === true
}

export async function GET(request) {
  if (!(await verifyAdmin(request))) return Response.json({ error: 'Unauthorized' }, { status: 401 })
  const sb = railwayAdmin()
  const { data: reports } = await sb.from('reports').select('*')
    .eq('reviewed', false).order('created_at', { ascending: false })
  return Response.json({ reports: reports || [] })
}

export async function PATCH(request) {
  if (!(await verifyAdmin(request))) return Response.json({ error: 'Unauthorized' }, { status: 401 })
  const { id } = await request.json()
  const sb = railwayAdmin()
  await sb.from('reports').update({ reviewed: true }).eq('id', id)
  return Response.json({ ok: true })
}
