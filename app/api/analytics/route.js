import { trackEvent } from '@/lib/analytics'

export async function POST(request) {
  try {
    const { event, meta } = await request.json()
    if (!event || typeof event !== 'string') {
      return Response.json({ error: 'Missing event' }, { status: 400 })
    }

    // Extract userId from the meta or leave null
    const userId = meta?.userId || null

    await trackEvent(event, {
      userId,
      sessionId: meta?.sessionId || null,
      meta,
      request,
    })

    return Response.json({ ok: true })
  } catch (err) {
    // Always return 200 — analytics should never show errors to users
    return Response.json({ ok: true })
  }
}
