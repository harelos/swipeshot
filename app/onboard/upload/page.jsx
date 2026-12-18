'use client'
import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowLeft, ArrowRight, Loader2, Check, X } from 'lucide-react'
import PhotoUploader from '@/components/PhotoUploader'
import AgeGate from '@/components/AgeGate'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import toast from 'react-hot-toast'

const GOOD_TIPS = [
  { emoji: '☀️', text: 'Natural daylight (near a window or outdoors)' },
  { emoji: '🔄', text: 'Multiple angles — front, side, and 3/4 view' },
  { emoji: '😊', text: 'At least one genuine smile' },
  { emoji: '📏', text: 'Face clearly visible, no sunglasses' },
]

const BAD_TIPS = [
  { emoji: '🚫', text: 'Group photos (AI can\'t tell who you are)' },
  { emoji: '🚫', text: 'Heavy filters or edited selfies' },
  { emoji: '🚫', text: 'Dark or blurry photos' },
  { emoji: '🚫', text: 'Same angle in every photo' },
]

export default function UploadPage() {
  const router = useRouter()
  const { uploadedPhotos, setUploadedPhotos, setPhysicalProfile } = useSessionStore()
  const [loading, setLoading] = useState(false)
  const canContinue = uploadedPhotos.length >= 3

  useEffect(() => { trackClientEvent(EVENTS.UPLOAD_START) }, [])

  async function handleContinue() {
    if (!canContinue || loading) return
    setLoading(true)
    try {
      toast.loading('Pixel is studying your photos…', { id: 'extract' })
      const extractRes = await apiFetch('/api/extract-identity', {
        method: 'POST',
        body: JSON.stringify({ photos: uploadedPhotos.map(p => p.base64) }),
      })
      const extractData = await extractRes.json()
      if (extractData.error) throw new Error(extractData.error)
      setPhysicalProfile(extractData.physicalProfile)
      trackClientEvent(EVENTS.UPLOAD_COMPLETE, { photoCount: uploadedPhotos.length })
      toast.success('Got it! Now tell Pixel about you.', { id: 'extract' })
      router.push('/onboard/chat')
    } catch (err) {
      toast.error('Something went wrong analyzing your photos. Try again.', { id: 'extract' })
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <AgeGate />
      <main className="min-h-screen flex flex-col max-w-md mx-auto px-5">
        <div className="flex items-center gap-3 py-5">
          <button onClick={() => router.push('/')} className="text-muted hover:text-white transition-colors">
            <ArrowLeft size={20} />
          </button>
          <div className="flex-1">
            <div className="flex gap-1">
              {[1, 2, 3].map(i => (
                <div key={i} className="h-1 flex-1 rounded-full"
                  style={{ background: i === 1 ? '#FF4C6A' : '#2A2A2A' }} />
              ))}
            </div>
          </div>
          <span className="text-xs text-muted">1 / 3</span>
        </div>

        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="flex-1 pb-8">
          <div className="mb-5">
            <h1 className="text-2xl font-bold mb-1">Drop your selfies</h1>
            <p className="text-muted text-sm">3–6 photos. The AI uses these to learn your face — better photos = better results.</p>
          </div>

          <PhotoUploader photos={uploadedPhotos} setPhotos={setUploadedPhotos} />

          {/* Photo quality guide */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.3 }}
            className="mt-5 grid grid-cols-2 gap-3"
          >
            {/* Good examples */}
            <div className="bg-surface border border-green-500/20 rounded-2xl p-3">
              <div className="flex items-center gap-1.5 mb-2.5">
                <div className="w-5 h-5 rounded-full bg-green-500/20 flex items-center justify-center">
                  <Check size={11} className="text-green-400" />
                </div>
                <p className="text-xs font-semibold text-green-400">What works</p>
              </div>
              <div className="space-y-2">
                {GOOD_TIPS.map((tip, i) => (
                  <p key={i} className="text-xs text-muted flex items-start gap-1.5">
                    <span className="flex-shrink-0">{tip.emoji}</span>
                    {tip.text}
                  </p>
                ))}
              </div>
            </div>

            {/* Bad examples */}
            <div className="bg-surface border border-red-500/20 rounded-2xl p-3">
              <div className="flex items-center gap-1.5 mb-2.5">
                <div className="w-5 h-5 rounded-full bg-red-500/20 flex items-center justify-center">
                  <X size={11} className="text-red-400" />
                </div>
                <p className="text-xs font-semibold text-red-400">What doesn't</p>
              </div>
              <div className="space-y-2">
                {BAD_TIPS.map((tip, i) => (
                  <p key={i} className="text-xs text-muted flex items-start gap-1.5">
                    <span className="flex-shrink-0">{tip.emoji}</span>
                    {tip.text}
                  </p>
                ))}
              </div>
            </div>
          </motion.div>
        </motion.div>

        <div className="pb-8 pt-4">
          <button
            onClick={handleContinue}
            disabled={!canContinue || loading}
            className="w-full py-4 rounded-2xl font-semibold text-white flex items-center justify-center gap-2 transition-all disabled:opacity-40"
            style={{ background: canContinue && !loading ? 'linear-gradient(135deg, #FF4C6A, #ff7043)' : '#2A2A2A' }}
          >
            {loading ? (
              <><Loader2 size={18} className="animate-spin" /> Analyzing photos…</>
            ) : (
              <>{canContinue ? 'Continue' : `Need ${3 - uploadedPhotos.length} more photo${3 - uploadedPhotos.length !== 1 ? 's' : ''}`} <ArrowRight size={18} /></>
            )}
          </button>
        </div>
      </main>
    </>
  )
}
