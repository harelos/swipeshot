const ACTIVE_SUBSCRIPTION_STATES = new Set([
  'SUBSCRIPTION_STATE_ACTIVE',
  'SUBSCRIPTION_STATE_IN_GRACE_PERIOD',
  'SUBSCRIPTION_STATE_PAUSED',
])

export function mapSubscriptionState(subscription = {}) {
  const state = subscription.subscriptionState || ''
  const lineItem = subscription.lineItems?.[0] || {}
  const expiry = lineItem.expiryTime || null

  if (ACTIVE_SUBSCRIPTION_STATES.has(state)) return { status: 'active', paid: true, expiresAt: expiry }
  if (state === 'SUBSCRIPTION_STATE_CANCELED') return { status: 'cancelled', paid: Boolean(expiry && new Date(expiry) > new Date()), expiresAt: expiry }
  if (state === 'SUBSCRIPTION_STATE_PENDING') return { status: 'pending', paid: false, expiresAt: null }
  if (state === 'SUBSCRIPTION_STATE_EXPIRED') return { status: 'expired', paid: false, expiresAt: expiry }
  return { status: 'revoked', paid: false, expiresAt: expiry }
}

export function mapOneTimeState(purchase = {}) {
  if (purchase.purchaseState === 0) return { status: 'active', paid: true, expiresAt: null }
  if (purchase.purchaseState === 2) return { status: 'pending', paid: false, expiresAt: null }
  return { status: 'revoked', paid: false, expiresAt: null }
}
