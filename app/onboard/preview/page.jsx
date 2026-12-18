'use client'
export const dynamic = 'force-dynamic'
import { useState, useRef, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowLeft, Loader2, Zap } from 'lucide-react'
import AgeGate from '@/components/AgeGate'
import Turnstile from '@/components/Turnstile'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import toast from 'react-hot-toast'

// Reassurance rotates while a user reviews their own generation inputs.
const STATS = [
  'Your reference photos and answers guide the result.',
  'Review every generated photo before you decide to use it.',
  'Choose a scene and style that feel true to you.',
  'Keep only the photos that you want in your profile.',
]

export default function PreviewPage() {
  const router = useRouter()
  const { personalityProfile, physicalProfile, uploadedPhotos, isPremium, setSessionId, setAnonId, getUserId } = useSessionStore()
  const [loading, setLoading] = useState(false)
  const [statIdx] = useState(() => Math.floor(Math.random() * STATS.length))
  const turnstileToken = useRef(null)

  useEffect(() => { trackClientEvent(EVENTS.PREVIEW_VIEW) }, [])

  async function handleGenerate() {
    if (loading) return
    setLoading(true)
    trackClientEvent(EVENTS.GENERATE_START, { isPremium })
    const userId = getUserId()
    try {
      toast.loading('Setting things up…', { id: 'session' })
      const sessionRes = await apiFetch('/api/session', {
        method: 'POST',
        body: JSON.stringify({ userId, physicalProfile, personalityProfile, isPremium }),
      })
      const { sessionId, userId: serverUserId, error: sErr, code } = await sessionRes.json()
      if (code === 'RATE_LIMITED') {
        toast.error('Daily limit reached. Try again tomorrow or upgrade.', { id: 'session' })
        setLoading(false)
        return
      }
      if (sErr) throw new Error(sErr)
      setSessionId(sessionId)
      if (serverUserId) setAnonId(serverUserId)

      toast.loading('Uploading your photos…', { id: 'session' })
      const uploadRes = await apiFetch('/api/upload', {
        method: 'POST',
        body: JSON.stringify({
          sessionId,
          photos: uploadedPhotos.map(p => ({ base64: p.base64, mimeType: 'image/jpeg' })),
        }),
      })
      const uploadData = await uploadRes.json()
      if (!uploadRes.ok || !uploadData.count) throw new Error(uploadData.error || 'Photo upload failed')

      toast.dismiss('session')
      // Store turnstile token for the generate page to use
      if (turnstileToken.current) {
        sessionStorage.setItem('__ts_token', turnstileToken.current)
      }
      router.push(`/generate?session=${sessionId}`)
    } catch (err) {
      toast.error('Setup failed. Try again.', { id: 'session' })
      console.error(err)
      setLoading(false)
    }
  }

  if (!personalityProfile) {
    return (
      <main className="min-h-screen flex items-center justify-center">
        <p className="text-muted">Something&apos;s missing. <a href="/onboard/upload" className="text-accent">Start over</a></p>
      </main>
    )
  }

  const vibe = personalityProfile.vibe_words?.join(' · ') || personalityProfile.energy || 'unique'
  const hobbies = personalityProfile.hobbies?.slice(0, 3).join(', ') || ''
  const travel = personalityProfile.travel?.[0] || ''
  const photoCount = isPremium ? 12 : 1

  return (
    <>
      <AgeGate />
      <main className="min-h-screen flex flex-col max-w-md mx-auto px-5">
        <div className="flex items-center gap-3 py-5">
          <button onClick={() => router.push('/onboard/chat')} className="text-muted hover:text-white transition-colors">
            <ArrowLeft size={20} />
          </button>
          <div className="flex-1">
            <div className="flex gap-1">
              {[1,2,3].map(i => <div key={i} className="h-1 flex-1 rounded-full" style={{ background: '#FF4C6A' }} />)}
            </div>
          </div>
          <span className="text-xs text-muted">3 / 3</span>
        </div>

        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="flex-1 pb-8 flex flex-col justify-between">
          <div>
            {/* Hero section */}
            <div className="text-center py-8">
              <motion.div initial={{ scale: 0.8 }} animate={{ scale: 1 }} transition={{ type: 'spring', bounce: 0.4 }}
                className="text-5xl mb-4">📸</motion.div>
              <h1 className="text-2xl font-bold mb-2">Pixel&apos;s locked in 🔥</h1>
              <p className="text-muted text-sm max-w-xs mx-auto">
                Based on your vibe — <span className="text-white font-medium">{vibe}</span>
                {hobbies ? ` · ${hobbies}` : ''}
                {travel ? ` · ${travel}` : ''} — Pixel knows exactly what to build.
              </p>
            </div>

            {/* Stat card */}
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }}
              className="rounded-2xl p-4 mb-4 text-sm text-center"
              style={{ background: 'rgba(255,76,106,0.08)', border: '1px solid rgba(255,76,106,0.2)' }}>
              <span className="text-accent font-medium">📊 </span>
              <span className="text-muted">{STATS[statIdx]}</span>
            </motion.div>

            {/* Photo thumbnails */}
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.4 }}
              className="bg-surface border border-border rounded-2xl p-4">
              <p className="text-xs text-muted mb-3">Your reference photos</p>
              <div className="flex gap-2">
                {uploadedPhotos.slice(0, 5).map((p, i) => (
                  <img key={i} src={p.preview} alt="" className="flex-1 h-16 object-cover rounded-xl" />
                ))}
                {uploadedPhotos.length > 5 && (
                  <div className="flex-1 h-16 rounded-xl bg-border flex items-center justify-center text-xs text-muted">
                    +{uploadedPhotos.length - 5}
                  </div>
                )}
              </div>
              <p className="text-xs text-muted mt-3 text-center">
                Generating <span className="text-white font-semibold">{photoCount} photos</span> · AI-powered · ready in ~30s
              </p>
            </motion.div>
          </div>

          {/* CTA */}
          <div className="pt-6">
            <Turnstile onToken={(token) => { turnstileToken.current = token }} />
            <motion.button
              whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }}
              onClick={handleGenerate}
              disabled={loading}
              className="w-full py-4 rounded-2xl font-bold text-white flex items-center justify-center gap-2 transition-all disabled:opacity-50 text-lg"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)', boxShadow: '0 8px 30px rgba(255,76,106,0.35)' }}
            >
              {loading
                ? <><Loader2 size={20} className="animate-spin" /> Hang tight…</>
                : <><Zap size={20} fill="white" /> Build my photos</>
              }
            </motion.button>
            <p className="text-center text-xs text-muted mt-2">Free · No signup needed · Takes ~30 seconds</p>
          </div>
        </motion.div>
      </main>
    </>
  )
}
