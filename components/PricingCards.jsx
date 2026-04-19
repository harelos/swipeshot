'use client'
import { useState } from 'react'
import { motion } from 'framer-motion'
import { Check, Zap, Sparkles, Crown, Star } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import { trackClientEvent, EVENTS } from '@/lib/analytics'
import toast from 'react-hot-toast'

const PLANS = [
  {
    id: 'starter',
    label: 'Starter',
    price: '$9.99',
    sub: 'per month',
    envKey: 'NEXT_PUBLIC_STRIPE_PRICE_STARTER',
    badge: null,
    icon: <Zap size={18} />,
    features: [
      '10 Shots per month',
      'Good quality photos',
      'No watermark',
      'Instant download',
    ],
    notIncluded: ['AI dating bios', 'Revisions'],
    color: '#2A2A2A',
  },
  {
    id: 'pro',
    label: 'Pro',
    price: '$29.99',
    sub: 'per month',
    envKey: 'NEXT_PUBLIC_STRIPE_PRICE_PRO',
    badge: 'Most popular',
    icon: <Star size={18} />,
    features: [
      '50 Shots per month',
      'HD quality photos',
      'AI-written dating bios',
      'Regenerate any photo you don\u2019t love',
      'Email support',
    ],
    notIncluded: [],
    color: 'linear-gradient(135deg, #FF4C6A, #ff7043)',
  },
  {
    id: 'personal',
    label: 'Personal',
    price: '$199',
    sub: 'per month',
    envKey: 'NEXT_PUBLIC_STRIPE_PRICE_PERSONAL',
    badge: 'Done for you',
    icon: <Crown size={18} />,
    features: [
      'Unlimited creations',
      '4K+ ultra-quality photos',
      'AI bios + custom rewrites',
      'Personal dating photo stylist',
      'Live chat support',
      'Priority rendering',
    ],
    notIncluded: [],
    color: 'linear-gradient(135deg, #a855f7, #6366f1)',
  },
]

export default function PricingCards({ sessionId }) {
  const { getUserId } = useSessionStore()
  const [loading, setLoading] = useState(null)

  async function handleSelect(plan) {
    const priceId = process.env[plan.envKey]
    if (!priceId) {
      toast.error('Payment not configured yet.')
      return
    }

    trackClientEvent(EVENTS.UPGRADE_CLICK, { plan: plan.id, price: plan.price })

    setLoading(plan.id)
    try {
      const res = await apiFetch('/api/stripe/checkout', {
        method: 'POST',
        body: JSON.stringify({
          priceId,
          userId: getUserId(),
          sessionId,
          tier: plan.id,
        }),
      })
      const data = await res.json()
      if (data.error) throw new Error(data.error)
      if (data.url) {
        trackClientEvent(EVENTS.PAYMENT_START, { plan: plan.id })
        window.location.href = data.url
      }
    } catch (err) {
      console.error('Checkout error:', err)
      toast.error('Something went wrong. Try again.')
    } finally {
      setLoading(null)
    }
  }

  return (
    <div className="space-y-4">
      {/* The photographer comparison — value anchor */}
      <div className="rounded-2xl border border-border bg-surface p-5 mb-2">
        <p className="text-xs text-muted font-medium mb-3 uppercase tracking-wider">Why people switch from photographers</p>
        <div className="space-y-3 text-sm">
          {[
            { label: 'Professional photoshoot', cost: '$200–500', pain: 'Awkward posing with a stranger' },
            { label: 'Travel + scheduling', cost: '$50+', pain: 'Weather cancels, rescheduling' },
            { label: 'Turnaround time', cost: '2–3 weeks', pain: 'You need photos now, not later' },
          ].map((item, i) => (
            <div key={i} className="flex justify-between items-start gap-3">
              <div className="flex-1 min-w-0">
                <p className="text-foreground font-medium">{item.label}</p>
                <p className="text-muted/60 text-xs mt-0.5">{item.pain}</p>
              </div>
              <span className="text-muted line-through text-sm whitespace-nowrap">{item.cost}</span>
            </div>
          ))}
        </div>
        <div className="border-t border-border mt-4 pt-3 text-center">
          <p className="text-muted text-sm">SwipeShot: same results, <span className="text-accent font-semibold">3 minutes</span>, from your couch</p>
        </div>
      </div>

      {PLANS.map((plan, i) => (
        <motion.div key={plan.id} initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
          transition={{ delay: i * 0.1 }}
          className={`relative rounded-2xl border p-5 ${plan.badge ? 'border-accent/50 bg-accent/5' : 'border-border bg-surface'}`}>
          {plan.badge && (
            <div className="absolute -top-3 left-4 px-3 py-0.5 rounded-full text-xs font-semibold"
              style={{ background: plan.id === 'personal' ? '#a855f7' : '#FF4C6A', color: '#fff' }}>
              {plan.badge}
            </div>
          )}
          <div className="flex items-start justify-between mb-4">
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-lg flex items-center justify-center"
                style={{ background: plan.id === 'personal' ? 'rgba(168,85,247,0.15)' : 'rgba(255,76,106,0.12)', color: plan.id === 'personal' ? '#a855f7' : '#FF4C6A' }}>
                {plan.icon}
              </div>
              <div>
                <h3 className="font-semibold text-lg">{plan.label}</h3>
                <p className="text-muted text-sm">{plan.sub}</p>
              </div>
            </div>
            <span className="text-2xl font-bold">{plan.price}</span>
          </div>
          <ul className="space-y-2 mb-5">
            {plan.features.map((f, j) => (
              <li key={j} className="flex items-center gap-2 text-sm text-muted">
                <Check size={14} className="text-accent flex-shrink-0" /> {f}
              </li>
            ))}
            {plan.notIncluded.map((f, j) => (
              <li key={`no-${j}`} className="flex items-center gap-2 text-sm text-muted/40">
                <span className="text-red-400/60 flex-shrink-0 text-xs">✗</span> {f}
              </li>
            ))}
          </ul>
          <button onClick={() => handleSelect(plan)} disabled={!!loading}
            className="w-full py-3 rounded-xl font-semibold text-sm transition-all flex items-center justify-center gap-2 disabled:opacity-60"
            style={{ background: typeof plan.color === 'string' && !plan.color.includes('gradient') ? plan.color : plan.color, color: 'white' }}>
            {loading === plan.id ? <span className="animate-pulse">Processing...</span> : <><Zap size={14} /> Get {plan.label}</>}
          </button>
        </motion.div>
      ))}
      <p className="text-center text-xs text-muted pt-2">All plans are monthly subscriptions. Cancel anytime. 100% money-back guarantee.</p>
    </div>
  )
}
