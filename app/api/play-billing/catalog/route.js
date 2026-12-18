import { getPlayBillingCatalog } from '@/lib/playBillingConfig'
import { ADDONS, PACKS } from '@/lib/packs'

export async function GET() {
  const catalog = getPlayBillingCatalog()
  if (!catalog.configured) return Response.json({ configured: false, error: 'Google Play Billing is not configured' }, { status: 503 })
  return Response.json({
    ...catalog,
    products: catalog.products.map((product) => ({ ...product, ...(PACKS[product.sku] ? { kind: 'pack' } : { kind: 'addon' }) })),
    packs: PACKS,
    addons: ADDONS,
  })
}
