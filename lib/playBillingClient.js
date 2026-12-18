'use client'
import { Capacitor } from '@capacitor/core'
import { NativePurchases, PURCHASE_TYPE } from '@capgo/native-purchases'
import { apiFetch } from './apiFetch'

export const isNativePlayBilling = () => Capacitor.isNativePlatform() && Capacitor.getPlatform() === 'android'

function transactionToPurchase(transaction) {
  return {
    productId: transaction.productIdentifier,
    productType: transaction.productType,
    purchaseToken: transaction.purchaseToken,
    purchaseState: transaction.purchaseState,
  }
}

function productType(type) {
  return type === 'subs' ? PURCHASE_TYPE.SUBS : PURCHASE_TYPE.INAPP
}

export async function getPlayCatalog() {
  const response = await apiFetch('/api/play-billing/catalog')
  const data = await response.json()
  if (!response.ok || !data.configured) throw new Error(data.error || 'Google Play Billing is not configured')
  return data
}

export async function buyPlayProduct(product) {
  if (!isNativePlayBilling()) throw new Error('Purchases are available in the Android app')
  const { isBillingSupported } = await NativePurchases.isBillingSupported()
  if (!isBillingSupported) throw new Error('Google Play Billing is unavailable on this device')
  const transaction = await NativePurchases.purchaseProduct({
    productIdentifier: product.id,
    productType: productType(product.type),
    // Server verification is the source of truth and acknowledges/consumes only
    // after Google Play verification succeeds.
    autoAcknowledgePurchases: false,
    ...(product.type === 'subs' ? { planIdentifier: product.basePlanId || undefined } : {}),
  })
  return transactionToPurchase(transaction)
}

export async function restorePlayPurchases() {
  if (!isNativePlayBilling()) throw new Error('Restore purchases is available in the Android app')
  await NativePurchases.restorePurchases()
  const [subscriptions, oneTime] = await Promise.all([
    NativePurchases.getPurchases({ productType: PURCHASE_TYPE.SUBS, onlyCurrentEntitlements: true }),
    NativePurchases.getPurchases({ productType: PURCHASE_TYPE.INAPP, onlyCurrentEntitlements: true }),
  ])
  return { purchases: [...subscriptions.purchases, ...oneTime.purchases].map(transactionToPurchase) }
}

export async function verifyPlayPurchase({ sessionId, productId, productType, purchaseToken }) {
  const response = await apiFetch('/api/play-billing/verify', {
    method: 'POST',
    body: JSON.stringify({ sessionId, productId, productType, purchaseToken }),
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(data.error || 'Purchase verification failed')
  return data
}

export function onPlayPurchase(listener) {
  if (!isNativePlayBilling()) return { remove: async () => {} }
  return NativePurchases.addListener('transactionUpdated', (transaction) => listener(transactionToPurchase(transaction)))
}
