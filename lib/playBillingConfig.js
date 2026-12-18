const PRODUCT_ID = /^[a-z0-9][a-z0-9_.-]{2,149}$/i
const TIERS = new Set(['starter', 'pro', 'personal'])
const TYPES = new Set(['subs', 'inapp'])

function configuredProducts() {
  const raw = process.env.PLAY_BILLING_PRODUCTS_JSON
  if (!raw) return []

  try {
    const parsed = JSON.parse(raw)
    const entries = Array.isArray(parsed) ? parsed : parsed.products
    if (!Array.isArray(entries)) return []
    return entries
      .filter((product) => PRODUCT_ID.test(product?.id) && TYPES.has(product?.type) && TIERS.has(product?.tier))
      .map((product) => ({
        id: product.id,
        type: product.type,
        tier: product.tier,
        basePlanId: typeof product.basePlanId === 'string' ? product.basePlanId : null,
        consumable: Boolean(product.consumable),
      }))
  } catch {
    return []
  }
}

export function getPlayBillingCatalog() {
  const packageName = process.env.GOOGLE_PLAY_PACKAGE_ID || ''
  const products = configuredProducts()
  return {
    configured: Boolean(packageName && products.length),
    packageName,
    products,
  }
}

export function findPlayProduct(productId, type) {
  return getPlayBillingCatalog().products.find((product) => product.id === productId && product.type === type) || null
}
