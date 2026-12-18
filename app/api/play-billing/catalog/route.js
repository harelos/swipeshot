import { getPlayBillingCatalog } from '@/lib/playBillingConfig'

export async function GET() {
  const catalog = getPlayBillingCatalog()
  if (!catalog.configured) return Response.json({ configured: false, error: 'Google Play Billing is not configured' }, { status: 503 })
  return Response.json(catalog)
}
