'use client'
import { Suspense, useState, useEffect, useRef } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import { Check, Loader2, Sparkles, Camera } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import toast from 'react-hot-toast'

const MESSAGES = [
  "Pixel is setting up your shoot…",
  "Matching scenes to your personality…",
  "Applying professional lighting…",
  "Locking in your facial features…",
  "Creating hyper-realistic details…",
  "Almost there — finalizing your photos…",
  "Your matches are going to love these.",
  "Profiles with pro photos get 3x more swipes.",
  "Final touches on the vibes…",
]

function GenerateInner() {
  const router = useRouter()
  const searchParams = useSearchParams()
  const sessionId = searchParams.get('session')
  const extra = searchParams.get('extra') === 'true'
  const { isPremium, getUserId } = useSessionStore()
  const [progress, setProgress] = useState(0)
  const [msgIdx, setMsgIdx] = useState(0)
  const started = useRef(false)
  const retryCount = useRef(0)

  useEffect(() => {
    if (sessionId && !started.current) {
      started.current = true
      startGeneration()
    }
    const msgInterval = setInterval(() => {
      setMsgIdx(prev => (prev + 1) % MESSAGES.length)
    }, 3500)
    return () => clearInterval(msgInterval)
  }, [sessionId])

  // Smooth progress animation — moves to 90% over ~40s then waits
  useEffect(() => {
    const progressInterval = setInterval(() => {
      setProgress(prev => {
        if (prev >= 90) return prev
        // Slow down as it approaches 90%
        const increment = prev < 30 ? 3 : prev < 60 ? 2 : 1
        return Math.min(prev + increment, 90)
      })
    }, 1000)
    return () => clearInterval(progressInterval)
  }, [])

  async function startGeneration() {
    try {
      // Retrieve turnstile token set by preview page
      const turnstileToken = sessionStorage.getItem('__ts_token') || undefined
      sessionStorage.removeItem('__ts_token')

      const res = await apiFetch('/api/generate', {
        method: 'POST',
        body: JSON.stringify({ sessionId, userId: getUserId(), isPremium, turnstileToken, extra }),
      })

      let data
      try {
        data = await res.json()
      } catch {
        throw new Error(`Server error (${res.status})`)
      }

      if (data.error) {
        if (data.code === 'DEVICE_LIMITED' || data.code === 'NO_CREDITS') {
          toast.error(data.error, { duration: 5000 })
          router.push(`/upgrade?session=${sessionId}`)
          return
        }
        throw new Error(data.error)
      }
      
      // Generation complete (inline mode) — go to results
      setProgress(100)
      setTimeout(() => router.push(`/results?session=${sessionId}`), 800)
    } catch (err) {
      console.error('Generation failed:', err.message)
      if (retryCount.current < 2) {
        retryCount.current++
        toast.error(err.message || 'Connection blip. Retrying…')
        setTimeout(startGeneration, 3000)
      } else {
        toast.error(err.message || 'Something went wrong. Let\'s try again.')
        router.push('/onboard/preview')
      }
    }
  }

  return (
    <main className="min-h-screen flex flex-col items-center justify-center p-6 text-center">
      <div className="w-full max-w-sm">
        <div className="relative w-24 h-24 mx-auto mb-12">
          <motion.div 
            animate={{ scale: [1, 1.15, 1], rotate: [0, 5, -5, 0] }}
            transition={{ duration: 3, repeat: Infinity }}
            className="absolute inset-0 bg-accent/20 rounded-full blur-2xl"
          />
          <div className="relative w-full h-full bg-surface border border-border rounded-full flex items-center justify-center overflow-hidden">
            <AnimatePresence mode="wait">
              <motion.div 
                key={msgIdx}
                initial={{ y: 20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                exit={{ y: -20, opacity: 0 }}
                className="text-3xl"
              >
                {['📸', '✨', '🎨', '🔥'][msgIdx % 4]}
              </motion.div>
            </AnimatePresence>
            <motion.div 
              className="absolute inset-0 border-2 border-accent rounded-full"
              animate={{ rotate: 360 }}
              transition={{ duration: 6, repeat: Infinity, ease: "linear" }}
            />
          </div>
        </div>

        <div className="h-16 mb-8 flex items-center justify-center">
          <AnimatePresence mode="wait">
            <motion.h2 
              key={msgIdx}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="text-xl font-semibold px-4"
            >
              {MESSAGES[msgIdx]}
            </motion.h2>
          </AnimatePresence>
        </div>

        <div className="space-y-4">
          <div className="w-full h-2.5 bg-surface rounded-full overflow-hidden border border-border">
            <motion.div 
              className="h-full rounded-full"
              style={{ background: 'linear-gradient(90deg, #FF4C6A, #ff7043)' }}
              initial={{ width: 0 }}
              animate={{ width: `${progress}%` }}
              transition={{ duration: 0.5 }}
            />
          </div>
          
          <div className="flex justify-between text-xs text-muted font-medium px-1">
            <span className="flex items-center gap-1.5">
              {progress < 100 ? (
                <><Loader2 size={12} className="animate-spin" /> Generating your photos</>
              ) : (
                <><Check size={12} className="text-green-500" /> Done!</>
              )}
            </span>
            <span>{Math.round(progress)}%</span>
          </div>
        </div>

        <div className="mt-12 p-5 rounded-2xl bg-surface/50 border border-border/50 text-left">
          <p className="text-xs text-muted leading-relaxed">
            <Sparkles size={12} className="inline mr-1 text-accent" />
            <span className="text-white font-medium">Powered by Ideogram</span> — advanced face identity AI ensures your photos look exactly like you, not a generic version.
          </p>
        </div>
      </div>
    </main>
  )
}

export default function GeneratePage() {
  return <Suspense fallback={<div className="min-h-screen bg-bg flex items-center justify-center"><div className="w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin" /></div>}><GenerateInner /></Suspense>
}
