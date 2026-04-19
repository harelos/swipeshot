import { supabaseAdmin } from '@/lib/supabase'

function verifyAdmin(request) {
  const key = request.headers.get('x-admin-key')
  return key === (process.env.NEXT_PUBLIC_ADMIN_PASSWORD || 'swipeshot-admin')
}

export async function GET(request) {
  if (!verifyAdmin(request)) return Response.json({ error: 'Unauthorized' }, { status: 401 })
  const sb = supabaseAdmin()
  const { data: reports } = await sb.from('reports').select('*')
    .eq('reviewed', false).order('created_at', { ascending: false })
  return Response.json({ reports: reports || [] })
}

export async function PATCH(request) {
  if (!verifyAdmin(request)) return Response.json({ error: 'Unauthorized' }, { status: 401 })
  const { id } = await request.json()
  const sb = supabaseAdmin()
  await sb.from('reports').update({ reviewed: true }).eq('id', id)
  return Response.json({ ok: true })
}
