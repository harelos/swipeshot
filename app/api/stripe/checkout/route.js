import Stripe from 'stripe'

const stripe = new Stripe(process.env.STRIPE_SECRET_KEY)

// Map tier names to Stripe price env vars
const TIER_PRICE_MAP = {
  starter: process.env.STRIPE_PRICE_STARTER,
  pro: process.env.STRIPE_PRICE_PRO,
  personal: process.env.STRIPE_PRICE_PERSONAL,
}

export async function POST(request) {
  try {
    const { priceId, userId, sessionId, tier } = await request.json()

    // Validate tier
    const resolvedTier = tier && TIER_PRICE_MAP[tier] ? tier : null
    const resolvedPriceId = priceId || (resolvedTier ? TIER_PRICE_MAP[resolvedTier] : null)
    if (!resolvedPriceId) {
      return Response.json({ error: 'Invalid plan selected' }, { status: 400 })
    }

    // All plans are subscriptions now
    const successUrl = `${process.env.NEXT_PUBLIC_APP_URL}/results?session=${sessionId}&upgraded=true&tier=${resolvedTier || 'pro'}`

    const session = await stripe.checkout.sessions.create({
      payment_method_types: ['card'],
      mode: 'subscription',
      line_items: [{ price: resolvedPriceId, quantity: 1 }],
      success_url: successUrl,
      cancel_url: `${process.env.NEXT_PUBLIC_APP_URL}/upgrade?session=${sessionId}`,
      metadata: { userId, sessionId, tier: resolvedTier || 'pro' },
      subscription_data: {
        metadata: { userId, tier: resolvedTier || 'pro' },
      },
      billing_address_collection: 'required',
      allow_promotion_codes: true,
    })

    return Response.json({ url: session.url })
  } catch (err) {
    console.error('Stripe checkout error:', err)
    return Response.json({ error: 'Checkout failed' }, { status: 500 })
  }
}
