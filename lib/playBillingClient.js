'use client'
import { Capacitor } from '@capacitor/core'
import { NativePurchases, PURCHASE_TYPE } from '@capgo/native-purchases'
import { apiFetch } from './apiFetch'

/**
 * Google Play one-time packs (no subscriptions).
 * The server verifies every purchase token, grants the photos once, then
 * consumes the purchase so the same pack can be bought again later.
 */
export const isNativePlayBilling = () => Capacitor.isNativePlatform() && Capacitor.getPlatform() === 'android'

function transactionToPurchase(transaction) {
  return {
    productId: transaction.productIdentifier,
    productType: 'inapp',
    purchaseToken: transaction.purchaseToken,
    purchaseState: transaction.purchaseState,
  }
}

export async function getPlayCatalog() {
  const response = await apiFetch('/api/play-billing/catalog')
  const data = await response.json().catch(() => ({}))
  if (!response.ok || !data.configured) throw new Error(data.error || 'Google Play Billing is not configured')
  return data
}

/** Localized prices from Google Play, keyed by sku ('starter', 'refresh', 'vip', 'travel15'). */
export async function getPlayPrices(catalog) {
  if (!isNativePlayBilling() || !catalog?.products?.length) return {}
  const { products } = await NativePurchases.getProducts({
    productIdentifiers: catalog.products.map((p) => p.id),
    productType: PURCHASE_TYPE.INAPP,
  })
  const bySku = {}
  for (const product of catalog.products) {
    const found = (products || []).find((p) => p.identifier === product.id)
    if (found?.priceString) bySku[product.sku] = found.priceString
  }
  return bySku
}

export async function buyPlayProduct(product) {
  if (!isNativePlayBilling()) throw new Error('Purchases are available in the Android app')
  const { isBillingSupported } = await NativePurchases.isBillingSupported()
  if (!isBillingSupported) throw new Error('Google Play Billing is unavailable on this device')
  const transaction = await NativePurchases.purchaseProduct({
    productIdentifier: product.id,
    productType: PURCHASE_TYPE.INAPP,
    // The server acknowledges/consumes only after Google Play verification succeeds.
    autoAcknowledgePurchases: false,
  })
  return transactionToPurchase(transaction)
}

export async function restorePlayPurchases() {
  if (!isNativePlayBilling()) throw new Error('Restore purchases is available in the Android app')
  await NativePurchases.restorePurchases()
  const oneTime = await NativePurchases.getPurchases({ productType: PURCHASE_TYPE.INAPP, onlyCurrentEntitlements: true })
  return { purchases: (oneTime.purchases || []).map(transactionToPurchase) }
}

export async function verifyPlayPurchase({ sessionId, productId, purchaseToken }) {
  const response = await apiFetch('/api/play-billing/verify', {
    method: 'POST',
    body: JSON.stringify({ sessionId, productId, productType: 'inapp', purchaseToken }),
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.error || 'Purchase verification failed')
  return data
}

export async function getPurchaseStatus(sessionId) {
  const response = await apiFetch(`/api/play-billing/status?sessionId=${encodeURIComponent(sessionId)}`)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.error || 'Could not read your purchase')
  return data
}

export function onPlayPurchase(listener) {
  if (!isNativePlayBilling()) return { remove: async () => {} }
  return NativePurchases.addListener('transactionUpdated', (transaction) => listener(transactionToPurchase(transaction)))
}
