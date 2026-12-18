'use client'
export const dynamic = 'force-dynamic'
import { Suspense, useEffect } from 'react'
import { useSearchParams, useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowLeft, Camera, MessageCircle, ImageIcon } from 'lucide-react'
import PricingCards from '@/components/PricingCards'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

function UpgradeInner() {
  const router = useRouter()
  const params = useSearchParams()
  const sessionId = params.get('session')

  useEffect(() => { trackClientEvent(EVENTS.UPGRADE_VIEW, { sessionId }) }, [])

  return (
    <main className="min-h-screen max-w-md mx-auto px-5 pb-12">
      <div className="flex items-center gap-3 py-5">
        <button onClick={() => router.back()} className="text-muted hover:text-white transition-colors">
          <ArrowLeft size={20} />
        </button>
        <h1 className="font-bold text-xl">Choose your plan</h1>
      </div>

      {/* Product process */}
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
        className="bg-surface border border-border rounded-2xl p-4 mb-6">
        <p className="text-sm font-semibold mb-3">What your plan supports</p>
        <div className="space-y-2.5 text-xs">
          <div className="flex items-start gap-2.5">
            <Camera size={14} className="text-accent mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">Reference-led generation</span> <span className="text-muted">starts with the selfies you upload.</span></div>
          </div>
          <div className="flex items-start gap-2.5">
            <MessageCircle size={14} className="text-accent mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">Personalized direction</span> <span className="text-muted">uses the preferences you share with Pixel.</span></div>
          </div>
          <div className="flex items-start gap-2.5">
            <ImageIcon size={14} className="text-accent mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">More photo options</span> <span className="text-muted">are available through the plan you choose in Google Play.</span></div>
          </div>
          <div className="flex items-start gap-2.5">
            <Camera size={14} className="text-green-400 mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">ProfileMuse</span> <span className="text-muted">lets you restore eligible purchases through Google Play.</span></div>
          </div>
        </div>
      </motion.div>

      <PricingCards sessionId={sessionId} />
    </main>
  )
}

export default function UpgradePage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-bg" />}>
      <UpgradeInner />
    </Suspense>
  )
}
