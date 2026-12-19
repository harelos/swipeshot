import crypto from 'node:crypto'
import { google } from 'googleapis'
import { mapOneTimeState, mapSubscriptionState } from './playPurchaseState.mjs'

const SCOPE = 'https://www.googleapis.com/auth/androidpublisher'

function credentials() {
  const encoded = process.env.GOOGLE_PLAY_SERVICE_ACCOUNT_JSON_BASE64
  if (!encoded) throw new Error('Play Billing verification is not configured')
  try {
    const parsed = JSON.parse(Buffer.from(encoded, 'base64').toString('utf8'))
    if (parsed.type !== 'service_account' || !parsed.client_email || !parsed.private_key) throw new Error('Invalid service account')
    return parsed
  } catch {
    throw new Error('Invalid Play Billing service account configuration')
  }
}

export function playPublisher() { return publisher() }

function publisher() {
  const auth = new google.auth.GoogleAuth({ credentials: credentials(), scopes: [SCOPE] })
  return google.androidpublisher({ version: 'v3', auth })
}

export const opaqueHash = (value) => crypto.createHash('sha256').update(value).digest('hex')
export const purchaseTokenHash = (token) => opaqueHash(token)

export async function verifyPlayPurchase({ packageName, product, purchaseToken }) {
  const api = publisher()
  if (product.type === 'subs') {
    const { data } = await api.purchases.subscriptionsv2.get({ packageName, token: purchaseToken })
    const purchasedProduct = data.lineItems?.some((item) => item.productId === product.id)
    if (!purchasedProduct) throw new Error('Purchase product does not match the configured catalog')
    return {
      ...mapSubscriptionState(data),
      acknowledgementPending: data.acknowledgementState === 'ACKNOWLEDGEMENT_STATE_PENDING',
      orderId: data.latestOrderId || null,
      raw: data,
    }
  }

  const { data } = await api.purchases.products.get({ packageName, productId: product.id, token: purchaseToken })
  return {
    ...mapOneTimeState(data),
    acknowledgementPending: data.acknowledgementState === 0,
    orderId: data.orderId || null,
    raw: data,
  }
}

export async function settlePlayPurchase({ packageName, product, purchaseToken, verification }) {
  if (!verification.paid || !verification.acknowledgementPending) return
  const api = publisher()
  if (product.type === 'subs') {
    await api.purchases.subscriptions.acknowledge({ packageName, subscriptionId: product.id, token: purchaseToken, requestBody: {} })
  } else if (product.consumable) {
    await api.purchases.products.consume({ packageName, productId: product.id, token: purchaseToken })
  } else {
    await api.purchases.products.acknowledge({ packageName, productId: product.id, token: purchaseToken, requestBody: {} })
  }
}
