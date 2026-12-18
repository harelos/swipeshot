'use client'
import { motion } from 'framer-motion'
import { useSessionStore } from '@/store/sessionStore'
import { useRouter } from 'next/navigation'

export default function WatermarkDisclosure({ sessionId, onContinueFree, onUpgrade }) {
  const { setWatermarkDisclosed, isPremium } = useSessionStore()
  const router = useRouter()

  if (isPremium) {
    setWatermarkDisclosed(true)
    return null
  }

  function handleContinueFree() {
    setWatermarkDisclosed(true)
    if (onContinueFree) onContinueFree()
  }

  function handleUpgrade() {
    if (onUpgrade) {
      onUpgrade()
    } else {
      router.push(`/upgrade?session=${sessionId}`)
    }
  }

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/80 backdrop-blur-sm p-4"
    >
      <motion.div
        initial={{ y: 60, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ type: 'spring', damping: 22 }}
        className="bg-surface border border-border rounded-2xl p-6 max-w-sm w-full"
      >
        <div className="text-2xl mb-3">✋</div>
        <h3 className="font-semibold text-lg mb-2">Quick heads up</h3>
        <p className="text-muted text-sm mb-5">
          Your <strong className="text-white">3 free photos</strong> will have a small ProfileMuse watermark.
          Upgrade to remove it and get <strong className="text-white">9 more photos</strong>.
          Either way — let&apos;s make something good.
        </p>
        <div className="flex flex-col gap-2">
          <button
            onClick={handleUpgrade}
            className="w-full py-3 rounded-xl font-semibold text-white text-sm"
            style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
          >
            Get the full set — $5.99
          </button>
          <button
            onClick={handleContinueFree}
            className="w-full py-3 rounded-xl text-muted text-sm border border-border hover:border-white/30 transition-colors"
          >
            Got it, continue free
          </button>
        </div>
      </motion.div>
    </motion.div>
  )
}
