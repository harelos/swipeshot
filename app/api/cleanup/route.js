import { railwayAdmin } from '@/lib/railwayClient'

export async function GET(request) {
  const auth = request.headers.get('authorization')
  if (auth !== `Bearer ${process.env.CRON_SECRET}`) {
    return new Response('Unauthorized', { status: 401 })
  }

  const sb = railwayAdmin()
  const now = new Date().toISOString()
  let deletedRefs = 0
  let deletedSessions = 0

  // Delete expired reference photos from storage + DB
  const { data: expiredRefs } = await sb
    .from('reference_photos').select('storage_path').lt('expires_at', now)

  if (expiredRefs?.length > 0) {
    await sb.storage.from('reference-photos').remove(expiredRefs.map(r => r.storage_path))
    await sb.from('reference_photos').delete().lt('expires_at', now)
    deletedRefs = expiredRefs.length
  }

  // Delete expired sessions + their generated photos
  const { data: expiredSessions } = await sb
    .from('sessions').select('id').lt('expires_at', now)

  if (expiredSessions?.length > 0) {
    for (const s of expiredSessions) {
      const { data: photos } = await sb
        .from('generated_photos').select('storage_path').eq('session_id', s.id)
      if (photos?.length > 0) {
        await sb.storage.from('generated-photos').remove(photos.map(p => p.storage_path))
      }
    }
    await sb.from('sessions').delete().lt('expires_at', now)
    deletedSessions = expiredSessions.length
  }

  console.log(`Cleanup: ${deletedRefs} ref photos, ${deletedSessions} sessions deleted`)
  return Response.json({ ok: true, deletedRefs, deletedSessions })
}
