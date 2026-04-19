import Stripe from 'stripe'
import { supabaseAdmin } from '@/lib/supabase'
import { provisionCredits } from '@/lib/credits'

const stripe = new Stripe(process.env.STRIPE_SECRET_KEY)

export async function POST(request) {
  const body = await request.text()
  const sig = request.headers.get('stripe-signature')

  let event
  try {
    event = stripe.webhooks.constructEvent(body, sig, process.env.STRIPE_WEBHOOK_SECRET)
  } catch (err) {
    console.error('Webhook signature error:', err.message)
    return new Response(`Webhook Error: ${err.message}`, { status: 400 })
  }

  const sb = supabaseAdmin()

  if (event.type === 'checkout.session.completed') {
    const session = event.data.object
    const { userId, tier } = session.metadata || {}
    if (!userId) return new Response('OK', { status: 200 })

    const resolvedTier = ['starter', 'pro', 'personal'].includes(tier) ? tier : 'pro'

    await sb.from('profiles').update({
      tier: resolvedTier,
      stripe_customer_id: session.customer,
      stripe_subscription_id: session.subscription || null,
    }).eq('id', userId)

    // Provision credits for the new subscriber
    await provisionCredits(userId, resolvedTier)
  }

  if (event.type === 'customer.subscription.updated') {
    const sub = event.data.object
    const tier = sub.metadata?.tier
    if (tier && ['starter', 'pro', 'personal'].includes(tier)) {
      // Tier change (upgrade/downgrade) — update tier and re-provision credits
      const { data: profile } = await sb.from('profiles')
        .select('id, tier')
        .eq('stripe_customer_id', sub.customer)
        .single()
      if (profile && profile.tier !== tier) {
        await sb.from('profiles').update({ tier }).eq('id', profile.id)
        await provisionCredits(profile.id, tier)
      }
    }
  }

  if (event.type === 'customer.subscription.deleted') {
    const sub = event.data.object
    await sb.from('profiles')
      .update({
        tier: 'free',
        stripe_subscription_id: null,
        credits_remaining: 0,
        credits_monthly: 0,
        credits_used_this_month: 0,
      })
      .eq('stripe_customer_id', sub.customer)
  }

  if (event.type === 'invoice.paid') {
    // Monthly renewal — reset credits
    const invoice = event.data.object
    if (invoice.billing_reason === 'subscription_cycle') {
      const { data: profile } = await sb.from('profiles')
        .select('id, tier')
        .eq('stripe_customer_id', invoice.customer)
        .single()
      if (profile && profile.tier !== 'free') {
        await provisionCredits(profile.id, profile.tier)
      }
    }
  }

  return new Response('OK', { status: 200 })
}
