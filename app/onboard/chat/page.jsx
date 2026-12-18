'use client'
import { useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowLeft } from 'lucide-react'
import PixelChat from '@/components/PixelChat'
import AgeGate from '@/components/AgeGate'
import { useSessionStore } from '@/store/sessionStore'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

export default function ChatPage() {
  const router = useRouter()
  const { physicalProfile, setPersonalityProfile } = useSessionStore()

  useEffect(() => { trackClientEvent(EVENTS.CHAT_START) }, [])

  function handleComplete(profile) {
    trackClientEvent(EVENTS.CHAT_COMPLETE)
    setPersonalityProfile(profile)
    router.push('/onboard/preview')
  }

  return (
    <>
      <AgeGate />
      <main className="min-h-screen flex flex-col max-w-md mx-auto px-5">
        {/* Header */}
        <div className="flex items-center gap-3 py-5">
          <button onClick={() => router.push('/onboard/upload')} className="text-muted hover:text-white transition-colors">
            <ArrowLeft size={20} />
          </button>
          <div className="flex-1">
            <div className="flex gap-1">
              {[1, 2, 3].map(i => (
                <div key={i} className="h-1 flex-1 rounded-full"
                  style={{ background: i <= 2 ? '#FF4C6A' : '#2A2A2A' }} />
              ))}
            </div>
          </div>
          <span className="text-xs text-muted">2 / 3</span>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-4"
        >
          <h1 className="text-2xl font-bold mb-1">Meet Pixel</h1>
          <p className="text-muted text-sm">Answer a few questions. The better Pixel knows you, the better the photos.</p>
        </motion.div>

        {/* Chat takes remaining height */}
        <div className="flex-1 flex flex-col pb-6 min-h-0" style={{ height: 'calc(100vh - 200px)' }}>
          <PixelChat onComplete={handleComplete} />
        </div>
      </main>
    </>
  )
}
