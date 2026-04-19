'use client'
export const dynamic = 'force-dynamic'
import { Suspense, useState, useEffect } from 'react'
import { useSearchParams, useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { Zap, ArrowRight, Check, X } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import { trackClientEvent, EVENTS } from '@/lib/analytics'
import toast from 'react-hot-toast'

function UpsellInner() {
  const router = useRouter()
  const params = useSearchParams()
  const sessionId = params.get('session')
  const { getUserId, setIsPremium } = useSessionStore()
  const [loading, setLoading] = useState(false)
  const [minutesLeft, setMinutesLeft] = useState(10)
  const [secondsLeft, setSecondsLeft] = useState(0)

  // Mark as premium since they just completed checkout
  useEffect(() => {
    setIsPremium(true)
    trackClientEvent(EVENTS.PAYMENT_COMPLETE, { sessionId })
  }, [])

  // Countdown timer for urgency
  useEffect(() => {
    const timer = setInterval(() => {
      setSecondsLeft(prev => {
        if (prev === 0) {
          setMinutesLeft(m => {
            if (m === 0) { clearInterval(timer); return 0 }
            return m - 1
          })
          return 59
        }
        return prev - 1
      })
    }, 1000)
    return () => clearInterval(timer)
  }, [])

  async function handleBuyUpsell() {
    const priceId = process.env.NEXT_PUBLIC_STRIPE_PRICE_EXTRA
    if (!priceId) {
      toast.error('Not available yet.')
      return
    }
    trackClientEvent(EVENTS.UPGRADE_CLICK, { plan: 'extra_photos', price: '$12.99' })
    setLoading(true)
    try {
      const res = await apiFetch('/api/stripe/checkout', {
        method: 'POST',
        body: JSON.stringify({
          priceId,
          userId: getUserId(),
          sessionId,
          isUpsell: true,
        }),
      })
      const data = await res.json()
      if (data.error) throw new Error(data.error)
      if (data.url) window.location.href = data.url
    } catch (err) {
      console.error('Upsell checkout error:', err)
      toast.error('Something went wrong. Try again.')
    } finally {
      setLoading(false)
    }
  }

  function handleSkip() {
    router.push(`/results?session=${sessionId}&upgraded=true`)
  }

  const timerExpired = minutesLeft === 0 && secondsLeft === 0

  return (
    <main className="min-h-screen flex flex-col items-center justify-center px-5">
      <div className="w-full max-w-sm">
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
          {/* Success badge */}
          <div className="text-center mb-6">
            <motion.div
              initial={{ scale: 0 }}
              animate={{ scale: 1 }}
              transition={{ type: 'spring', bounce: 0.5 }}
              className="w-16 h-16 rounded-full mx-auto mb-4 flex items-center justify-center"
              style={{ background: 'rgba(74, 222, 128, 0.15)', border: '2px solid rgba(74, 222, 128, 0.4)' }}
            >
              <Check size={28} className="text-green-400" />
            </motion.div>
            <h1 className="text-2xl font-bold mb-1">Payment confirmed!</h1>
            <p className="text-muted text-sm">Your 12 premium photos are being prepared.</p>
          </div>

          {/* One-time offer */}
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.3 }}
            className="rounded-2xl p-5 mb-4"
            style={{ background: 'linear-gradient(135deg, rgba(255,76,106,0.12), rgba(255,112,67,0.12))', border: '1px solid rgba(255,76,106,0.3)' }}
          >
            <div className="text-center mb-4">
              <p className="text-xs text-accent font-semibold uppercase tracking-wider mb-1">One-time offer</p>
              <h2 className="text-xl font-bold mb-1">Double your photo pack</h2>
              <p className="text-muted text-sm">Get 12 <span className="text-white font-medium">additional</span> scenes for just</p>
              <div className="flex items-center justify-center gap-2 mt-2">
                <span className="text-muted line-through text-lg">$24.99</span>
                <span className="text-3xl font-bold text-accent">$12.99</span>
              </div>
              <p className="text-xs text-muted mt-1">48% off — only available right now</p>
            </div>

            {/* Timer */}
            {!timerExpired && (
              <div className="flex items-center justify-center gap-2 mb-4">
                <div className="bg-black/30 rounded-lg px-3 py-1.5 text-center min-w-[3rem]">
                  <span className="text-white font-bold text-lg">{String(minutesLeft).padStart(2, '0')}</span>
                  <p className="text-[10px] text-muted">MIN</p>
                </div>
                <span className="text-muted text-lg font-bold">:</span>
                <div className="bg-black/30 rounded-lg px-3 py-1.5 text-center min-w-[3rem]">
                  <span className="text-white font-bold text-lg">{String(secondsLeft).padStart(2, '0')}</span>
                  <p className="text-[10px] text-muted">SEC</p>
                </div>
              </div>
            )}

            {/* Benefits */}
            <div className="space-y-2 mb-5">
              {[
                '12 more unique scenes & backgrounds',
                'More variety = more matches on different apps',
                'Same premium quality & instant download',
              ].map((benefit, i) => (
                <div key={i} className="flex items-center gap-2 text-sm text-muted">
                  <Check size={14} className="text-green-400 flex-shrink-0" />
                  <span>{benefit}</span>
                </div>
              ))}
            </div>

            <button
              onClick={handleBuyUpsell}
              disabled={loading}
              className="w-full py-3.5 rounded-xl font-bold text-white flex items-center justify-center gap-2 disabled:opacity-60 text-base"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)', boxShadow: '0 6px 25px rgba(255,76,106,0.3)' }}
            >
              {loading ? (
                <span className="animate-pulse">Processing…</span>
              ) : (
                <>
                  <Zap size={16} fill="white" />
                  Yes! Add 12 more for $12.99
                </>
              )}
            </button>
          </motion.div>

          {/* Skip link */}
          <button
            onClick={handleSkip}
            className="w-full text-center text-sm text-muted/60 hover:text-muted py-3 transition-colors"
          >
            No thanks, take me to my photos →
          </button>
        </motion.div>
      </div>
    </main>
  )
}

export default function UpsellPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-bg" />}>
      <UpsellInner />
    </Suspense>
  )
}
