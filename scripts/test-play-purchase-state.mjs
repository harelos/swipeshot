import assert from 'node:assert/strict'
import { mapOneTimeState, mapSubscriptionState } from '../lib/playPurchaseState.mjs'

const future = new Date(Date.now() + 86_400_000).toISOString()
const past = new Date(Date.now() - 86_400_000).toISOString()

assert.deepEqual(mapOneTimeState({ purchaseState: 0 }), { status: 'active', paid: true, expiresAt: null })
assert.deepEqual(mapOneTimeState({ purchaseState: 2 }), { status: 'pending', paid: false, expiresAt: null })
assert.deepEqual(mapOneTimeState({ purchaseState: 1 }), { status: 'revoked', paid: false, expiresAt: null })
assert.deepEqual(mapSubscriptionState({ subscriptionState: 'SUBSCRIPTION_STATE_ACTIVE', lineItems: [{ expiryTime: future }] }), { status: 'active', paid: true, expiresAt: future })
assert.deepEqual(mapSubscriptionState({ subscriptionState: 'SUBSCRIPTION_STATE_CANCELED', lineItems: [{ expiryTime: future }] }), { status: 'cancelled', paid: true, expiresAt: future })
assert.deepEqual(mapSubscriptionState({ subscriptionState: 'SUBSCRIPTION_STATE_CANCELED', lineItems: [{ expiryTime: past }] }), { status: 'cancelled', paid: false, expiresAt: past })
assert.deepEqual(mapSubscriptionState({ subscriptionState: 'SUBSCRIPTION_STATE_EXPIRED', lineItems: [{ expiryTime: past }] }), { status: 'expired', paid: false, expiresAt: past })

console.log('PLAY PURCHASE STATE TESTS OK')
