'use client'
export const dynamic = 'force-dynamic'
import { Suspense } from 'react'
import { useEffect, useState, useRef, useCallback } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import { RefreshCw, ArrowRight, Star, Loader2, Copy, Check, FileText, Zap, Crown } from 'lucide-react'
import PhotoCard from '@/components/PhotoCard'
import LockedCard from '@/components/LockedCard'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import toast from 'react-hot-toast'

const BIO_STYLE_LABELS = { witty: '😏 Witty', genuine: '💛 Genuine', bold: '🔥 Bold' }

function ResultsInner() {
  const router = useRouter()
  const params = useSearchParams()
  const sessionId = params.get('session')
  const { generatedPhotos, setGeneratedPhotos, isPremium, setIsPremium, user, setUser, tier, setTier, creditsRemaining, setCreditsRemaining } = useSessionStore()
  const [photos, setPhotos] = useState([])
  const [loading, setLoading] = useState(true)
  const [generating, setGenerating] = useState(false)
  const [revisingId, setRevisingId] = useState(null)
  const pollRef = useRef(null)
  const pollCount = useRef(0)

  // Email gate state
  const [showEmailGate, setShowEmailGate] = useState(false)
  const [email, setEmail] = useState('')
  const [emailSubmitting, setEmailSubmitting] = useState(false)
  const [emailDone, setEmailDone] = useState(false)

  // Bio state
  const [bios, setBios] = useState(null)
  const [biosLoading, setBiosLoading] = useState(false)
  const [copiedIdx, setCopiedIdx] = useState(null)

  useEffect(() => { trackClientEvent(EVENTS.RESULTS_VIEW, { sessionId, isPremium }) }, [])

  useEffect(() => {
    if (!sessionId) return
    apiFetch(`/api/play-billing/status?sessionId=${encodeURIComponent(sessionId)}`).then(async (response) => {
      if (!response.ok) return
      const entitlement = await response.json()
      setTier(entitlement.tier || 'free')
      setIsPremium(Boolean(entitlement.isPaid))
    }).catch(() => {})
  }, [sessionId, setTier, setIsPremium])

  const fetchPhotos = useCallback(async () => {
    if (!sessionId) return
    try {
      const res = await apiFetch(`/api/photos?sessionId=${sessionId}`)
      const data = await res.json()
      const fetched = data.photos || []
      if (fetched.length > 0) {
        setPhotos(fetched)
        setGeneratedPhotos(fetched)
        setLoading(false)
        setGenerating(false)
        // Stop polling once we have photos
        if (pollRef.current) {
          clearInterval(pollRef.current)
          pollRef.current = null
        }
        // Show email gate if user not signed up and photos are ready
        if (!user?.email && !emailDone) {
          setTimeout(() => setShowEmailGate(true), 2000)
        }
        // Fetch bios for Pro+ users
        if ((tier === 'pro' || tier === 'personal') && !bios && !biosLoading) {
          fetchBios()
        }
      } else {
        // No photos yet — might still be generating
        pollCount.current++
        if (pollCount.current > 45) {
          // 3 minutes max, stop polling
          setLoading(false)
          setGenerating(false)
          if (pollRef.current) clearInterval(pollRef.current)
        } else {
          setGenerating(true)
          setLoading(false)
        }
      }
    } catch (err) {
      console.error('Photo fetch error:', err)
      setLoading(false)
    }
  }, [sessionId, user, emailDone])

  useEffect(() => {
    if (!sessionId) return

    // Try store first
    if (generatedPhotos.length > 0) {
      setPhotos(generatedPhotos)
      setLoading(false)
      if (!user?.email && !emailDone) {
        setTimeout(() => setShowEmailGate(true), 2000)
      }
      return
    }

    // Initial fetch
    fetchPhotos()

    // Poll every 4s until photos arrive
    pollRef.current = setInterval(fetchPhotos, 4000)

    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [sessionId])

  async function handleEmailSubmit(e) {
    e.preventDefault()
    if (!email || emailSubmitting) return
    setEmailSubmitting(true)
    try {
      const response = await apiFetch('/api/register', {
        method: 'POST',
        body: JSON.stringify({
          email,
          sessionId,
        }),
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok || !data.userId) throw new Error(data.error || 'Unable to save email')

      setUser({ id: data.userId, email: data.email })
      setEmailDone(true)
      setShowEmailGate(false)
    } catch (err) {
      toast.error(err.message || 'We could not save your email. Please try again.')
      // Keep the email gate open so the user can retry.
    } finally {
      setEmailSubmitting(false)
    }
  }

  async function fetchBios() {
    setBiosLoading(true)
    try {
      const res = await apiFetch('/api/bio', {
        method: 'POST',
        body: JSON.stringify({ sessionId }),
      })
      const data = await res.json()
      if (data.bios) setBios(data.bios)
    } catch (err) {
      console.error('Bio fetch error:', err)
    } finally {
      setBiosLoading(false)
    }
  }

  function copyBio(text, idx) {
    navigator.clipboard.writeText(text)
    setCopiedIdx(idx)
    setTimeout(() => setCopiedIdx(null), 2000)
  }

  // Revision handler — regenerate a photo using 1 Shot
  async function handleRevision(photoId) {
    setRevisingId(photoId)
    try {
      const res = await apiFetch('/api/generate', {
        method: 'POST',
        body: JSON.stringify({
          sessionId,
          userId: user?.id || useSessionStore.getState().getUserId(),
          isPremium: true,
          revisionOf: photoId,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        toast.error(data.error || 'Revision failed')
        if (data.code === 'NO_CREDITS') {
          // Redirect to upgrade
          router.push(`/upgrade?session=${sessionId}`)
        }
        return
      }
      // Refresh photos
      await fetchPhotos()
      if (creditsRemaining > 0) setCreditsRemaining(creditsRemaining - 1)
      trackClientEvent(EVENTS.REVISION_USED, { sessionId, photoId })
    } catch (err) {
      toast.error('Revision failed. Try again.')
    } finally {
      setRevisingId(null)
    }
  }

  const hasRevisions = tier !== 'free'
  const unlockedPhotos = photos.filter(p => !p.is_locked)
  const showUpsell = tier === 'free'
  // Paid state is set only after server-side Google Play verification.
  const justUpgraded = false

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center space-y-3">
          <div className="w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin mx-auto" />
          <p className="text-muted text-sm">Loading your photos…</p>
        </div>
      </div>
    )
  }

  return (
    <main className="min-h-screen max-w-md mx-auto px-5 pb-12">
      {/* Email gate overlay */}
      <AnimatePresence>
        {showEmailGate && !emailDone && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/80 backdrop-blur-sm z-50 flex items-center justify-center p-6"
          >
            <motion.div
              initial={{ scale: 0.9, y: 20 }}
              animate={{ scale: 1, y: 0 }}
              exit={{ scale: 0.9, y: 20 }}
              className="bg-surface border border-border rounded-3xl p-6 w-full max-w-sm"
            >
              <div className="text-center mb-5">
                <div className="text-4xl mb-3">📸</div>
                <h2 className="text-xl font-bold mb-1">Your photos are ready!</h2>
                <p className="text-muted text-sm">
                  Enter your email to view & download. We'll save your results so you can come back anytime.
                </p>
              </div>
              <form onSubmit={handleEmailSubmit} className="space-y-3">
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="your@email.com"
                  className="w-full px-4 py-3 rounded-xl bg-bg border border-border text-white placeholder:text-muted/50 focus:outline-none focus:border-accent text-sm"
                  autoFocus
                />
                <button
                  type="submit"
                  disabled={emailSubmitting || !email}
                  className="w-full py-3 rounded-xl font-semibold text-white flex items-center justify-center gap-2 disabled:opacity-50"
                  style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
                >
                  {emailSubmitting ? (
                    <><Loader2 size={16} className="animate-spin" /> Saving…</>
                  ) : (
                    <>View my photos <ArrowRight size={16} /></>
                  )}
                </button>
              </form>
              <p className="text-xs text-muted text-center mt-3">
                No spam. We just need your email to save your photos.
              </p>
              <button
                onClick={() => { setEmailDone(true); setShowEmailGate(false) }}
                className="w-full text-xs text-muted/50 hover:text-muted mt-3 text-center"
              >
                Skip for now
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="py-5 flex items-center justify-between">
        <div>
          <h1 className="font-bold text-xl">Your photos ✨</h1>
          <p className="text-muted text-sm">
            {generating ? 'Generating…' : `${photos.length} photo${photos.length !== 1 ? 's' : ''} ready`}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {tier !== 'free' && (
            <div className="flex items-center gap-1.5 text-xs bg-surface border border-border rounded-xl px-3 py-2">
              <Zap size={12} className="text-amber-400" />
              <span className="text-muted">{creditsRemaining} Shots left</span>
            </div>
          )}
          {tier !== 'free' && (
            <button onClick={() => router.push('/onboard/upload')}
              className="flex items-center gap-1.5 text-xs text-muted hover:text-white transition-colors border border-border rounded-xl px-3 py-2">
              <RefreshCw size={12} /> New session
            </button>
          )}
        </div>
      </div>

      {generating && unlockedPhotos.length === 0 && (
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-center py-16"
        >
          <div className="w-12 h-12 border-2 border-accent border-t-transparent rounded-full animate-spin mx-auto mb-4" />
          <p className="text-sm text-muted">Pixel is crafting your photos…</p>
          <p className="text-xs text-muted/60 mt-1">They'll appear here as they're ready</p>
        </motion.div>
      )}

      {unlockedPhotos.length > 0 ? (
        <div className="grid grid-cols-2 gap-3 mb-6">
          {unlockedPhotos.map((photo, i) => (
            <PhotoCard
              key={photo.id}
              photo={photo}
              index={i}
              sessionId={sessionId}
              onRevision={hasRevisions && creditsRemaining > 0 ? handleRevision : null}
            />
          ))}
        </div>
      ) : !generating && (
        <div className="text-center py-12 text-muted text-sm">
          No photos yet. <button className="text-accent" onClick={() => router.push(`/generate?session=${sessionId}`)}>Try again</button>
        </div>
      )}

      {/* Just upgraded — prompt to generate photos */}
      {justUpgraded && !generating && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-6 rounded-2xl p-5 text-center"
          style={{ background: 'linear-gradient(135deg, rgba(255,76,106,0.15), rgba(255,112,67,0.15))', border: '1px solid rgba(255,76,106,0.3)' }}
        >
          <div className="text-3xl mb-2">🎉</div>
          <p className="font-semibold mb-1">You&apos;re on {tier === 'personal' ? 'Personal' : tier === 'pro' ? 'Pro' : 'Starter'}!</p>
          <p className="text-muted text-sm mb-4">
            Generate your {tier === 'personal' ? '4K+' : tier === 'pro' ? 'HD' : ''} photos now.
          </p>
          <button
            onClick={() => router.push(`/generate?session=${sessionId}`)}
            className="w-full py-3 rounded-xl font-semibold text-white flex items-center justify-center gap-2"
            style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
          >
            Generate my photos <ArrowRight size={16} />
          </button>
        </motion.div>
      )}

      {showUpsell && unlockedPhotos.length > 0 && (
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="mb-6">
          <div className="mb-3">
            <p className="text-sm font-medium mb-1">
              Love what you see? <span style={{ color: '#FF4C6A' }}>Get the full experience.</span>
            </p>
            <p className="text-xs text-muted mb-3">More photo options · Download access · Personalized scenes</p>
            <div className="grid grid-cols-3 gap-2 mb-3">
              {Array.from({ length: 6 }).map((_, i) => (
                <LockedCard key={i} index={i} onUnlock={() => router.push(`/upgrade?session=${sessionId}`)} />
              ))}
            </div>
          </div>
          <div className="rounded-2xl p-5 text-center"
            style={{ background: 'linear-gradient(135deg, rgba(255,76,106,0.15), rgba(255,112,67,0.15))', border: '1px solid rgba(255,76,106,0.3)' }}>
            <p className="font-semibold mb-1">Unlock your dating photos</p>
            <p className="text-muted text-sm mb-4">See the available plans in the ProfileMuse Android app.</p>
            <button onClick={() => router.push(`/upgrade?session=${sessionId}`)}
              className="w-full py-3 rounded-xl font-semibold text-white flex items-center justify-center gap-2"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
              See plans <ArrowRight size={16} />
            </button>
          </div>
        </motion.div>
      )}

      {/* Upgrade nudge for Starter → Pro */}
      {tier === 'starter' && unlockedPhotos.length > 0 && (
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
          className="mb-6 rounded-2xl p-4 border border-amber-500/30"
          style={{ background: 'linear-gradient(135deg, rgba(255,191,71,0.08), rgba(255,112,67,0.08))' }}>
          <div className="flex items-center gap-2 mb-2">
            <Star size={14} className="text-amber-400" />
            <p className="text-sm font-medium">Want HD quality + AI dating bios?</p>
          </div>
          <p className="text-xs text-muted mb-3">Pro gives you 50 Shots/mo in HD with personalized bios that get replies.</p>
          <button onClick={() => router.push(`/upgrade?session=${sessionId}`)}
            className="w-full py-2.5 rounded-xl text-sm font-semibold text-white flex items-center justify-center gap-2"
            style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
            Upgrade to Pro — $29.99/mo <ArrowRight size={14} />
          </button>
        </motion.div>
      )}

      {/* AI Dating Bios — Pro+ only */}
      {(tier === 'pro' || tier === 'personal') && bios && bios.length > 0 && (
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="mb-6">
          <div className="flex items-center gap-2 mb-3">
            <FileText size={16} className="text-accent" />
            <h2 className="font-semibold text-base">Your dating bios</h2>
          </div>
          <p className="text-muted text-xs mb-3">3 styles based on your personality. Copy and paste into your dating app.</p>
          <div className="space-y-2.5">
            {bios.map((bio, i) => (
              <div key={i} className="bg-surface border border-border rounded-2xl p-4">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-medium">{BIO_STYLE_LABELS[bio.style] || bio.style}</span>
                  <button
                    onClick={() => copyBio(bio.text, i)}
                    className="flex items-center gap-1 text-xs text-muted hover:text-accent transition-colors"
                  >
                    {copiedIdx === i ? <><Check size={12} className="text-green-400" /> Copied!</> : <><Copy size={12} /> Copy</>}
                  </button>
                </div>
                <p className="text-sm text-white/90 leading-relaxed">&ldquo;{bio.text}&rdquo;</p>
              </div>
            ))}
          </div>
        </motion.div>
      )}
      {(tier === 'pro' || tier === 'personal') && biosLoading && (
        <div className="mb-6 text-center py-4">
          <Loader2 size={16} className="animate-spin text-accent mx-auto mb-2" />
          <p className="text-xs text-muted">Writing your dating bios…</p>
        </div>
      )}

      <div className="flex justify-center gap-4 mt-6">
        <a href="/privacy" className="text-xs text-muted hover:text-white">Privacy</a>
        <a href="/terms" className="text-xs text-muted hover:text-white">Terms</a>
      </div>
    </main>
  )
}

export default function ResultsPage() {
  return (
    <Suspense fallback={<div className="min-h-screen bg-bg flex items-center justify-center"><div className="w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin" /></div>}>
      <ResultsInner />
    </Suspense>
  )
}
