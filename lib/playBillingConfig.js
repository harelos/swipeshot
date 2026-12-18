import { SKU_KINDS } from './packs.js'

const PRODUCT_ID = /^[a-z0-9][a-z0-9_.-]{2,149}$/i

/**
 * PLAY_BILLING_PRODUCTS_JSON maps the Play Console product ids to what they
 * sell, for example:
 * {"products":[{"id":"pm_pack_starter","type":"inapp","sku":"starter"}, ...]}
 * Only one-time ("inapp") products are accepted: subscriptions were retired.
 * All packs are consumable so the same person can buy again later; the server
 * grants credits once per purchase token before consuming it.
 */
function configuredProducts() {
  const raw = process.env.PLAY_BILLING_PRODUCTS_JSON
  if (!raw) return []
  try {
    const parsed = JSON.parse(raw)
    const entries = Array.isArray(parsed) ? parsed : parsed.products
    if (!Array.isArray(entries)) return []
    return entries
      .map((product) => ({ ...product, sku: product?.sku || product?.tier }))
      .filter((product) => PRODUCT_ID.test(product?.id) && product?.type === 'inapp' && SKU_KINDS.has(product?.sku))
      .map((product) => ({ id: product.id, type: 'inapp', sku: product.sku, consumable: product.consumable !== false }))
  } catch {
    return []
  }
}

export function getPlayBillingCatalog() {
  const packageName = process.env.GOOGLE_PLAY_PACKAGE_ID || ''
  const products = configuredProducts()
  return { configured: Boolean(packageName && products.length), packageName, products }
}

export function findPlayProduct(productId, type) {
  return getPlayBillingCatalog().products.find((product) => product.id === productId && product.type === type) || null
}
