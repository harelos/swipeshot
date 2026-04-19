'use client'
export const dynamic = 'force-dynamic'
import { Suspense, useEffect } from 'react'
import { useSearchParams, useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowLeft, Camera, Clock, DollarSign, Frown } from 'lucide-react'
import PricingCards from '@/components/PricingCards'
import { trackClientEvent, EVENTS } from '@/lib/analytics'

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

      {/* Photographer comparison — value anchor */}
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
        className="bg-surface border border-border rounded-2xl p-4 mb-6">
        <p className="text-sm font-semibold mb-3">Why people switch from photographers</p>
        <div className="space-y-2.5 text-xs">
          <div className="flex items-start gap-2.5">
            <DollarSign size={14} className="text-red-400 mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">$200–$500</span> <span className="text-muted">per session with a photographer. Good photos aren&apos;t cheap.</span></div>
          </div>
          <div className="flex items-start gap-2.5">
            <Clock size={14} className="text-red-400 mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">2–3 weeks</span> <span className="text-muted">to get edited photos back. Your profile sits empty.</span></div>
          </div>
          <div className="flex items-start gap-2.5">
            <Frown size={14} className="text-red-400 mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">Awkward posing</span> <span className="text-muted">in public. Most people hate it. It shows in the photos.</span></div>
          </div>
          <div className="flex items-start gap-2.5">
            <Camera size={14} className="text-green-400 mt-0.5 shrink-0" />
            <div><span className="text-white font-medium">SwipeShot</span> <span className="text-muted">— upload a selfie, get 10+ photos in 3 minutes. From $9.99/mo.</span></div>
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
