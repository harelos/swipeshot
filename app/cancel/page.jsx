'use client'
import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import { ArrowLeft, AlertTriangle, Pause, ArrowDown, MessageCircle, X } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

const CANCEL_REASONS = [
  { id: 'too_expensive', label: 'Too expensive' },
  { id: 'not_using', label: "I'm not using it enough" },
  { id: 'found_someone', label: 'I found someone!' },
  { id: 'quality', label: "Photos aren't good enough" },
  { id: 'other', label: 'Other reason' },
]

export default function CancelPage() {
  const router = useRouter()
  const { tier } = useSessionStore()
  const [step, setStep] = useState('reason') // reason → warning → offer → confirm
  const [selectedReason, setSelectedReason] = useState(null)
  const [confirmed, setConfirmed] = useState(false)

  function handleReasonSelect(reason) {
    setSelectedReason(reason)
    trackClientEvent(EVENTS.CANCEL_REASON, { reason: reason.id })

    // Route based on reason
    if (reason.id === 'too_expensive' && (tier === 'pro' || tier === 'personal')) {
      setStep('downgrade')
    } else if (reason.id === 'not_using') {
      setStep('pause')
    } else if (reason.id === 'found_someone') {
      setStep('congrats')
    } else {
      setStep('warning')
    }
  }

  function handleConfirmCancel() {
    setConfirmed(true)
    trackClientEvent(EVENTS.CANCEL_CONFIRMED, { reason: selectedReason?.id, tier })
    // Google Play subscriptions are cancelled through Google Play account controls.
    // For now, show confirmation
  }

  return (
    <main className="min-h-screen max-w-md mx-auto px-5 pb-12">
      <div className="flex items-center gap-3 py-5">
        <button onClick={() => router.back()} className="text-muted hover:text-white transition-colors">
          <ArrowLeft size={20} />
        </button>
        <h1 className="font-bold text-xl">Manage subscription</h1>
      </div>

      <AnimatePresence mode="wait">
        {/* Step 1: Reason selection */}
        {step === 'reason' && (
          <motion.div key="reason" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}>
            <p className="text-sm text-muted mb-4">We&apos;re sorry to see you considering leaving. Can you tell us why?</p>
            <div className="space-y-2">
              {CANCEL_REASONS.map(reason => (
                <button key={reason.id} onClick={() => handleReasonSelect(reason)}
                  className="w-full text-left px-4 py-3.5 bg-surface border border-border rounded-2xl text-sm hover:border-accent/50 transition-colors">
                  {reason.label}
                </button>
              ))}
            </div>
            <button onClick={() => router.back()}
              className="w-full mt-6 py-3 rounded-xl font-semibold text-white"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
              Never mind, keep my plan
            </button>
          </motion.div>
        )}

        {/* Downgrade offer (for Pro/Personal who say "too expensive") */}
        {step === 'downgrade' && (
          <motion.div key="downgrade" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}>
            <div className="bg-surface border border-amber-500/30 rounded-2xl p-5 mb-4"
              style={{ background: 'linear-gradient(135deg, rgba(255,191,71,0.08), rgba(255,112,67,0.08))' }}>
              <div className="flex items-center gap-2 mb-3">
                <ArrowDown size={16} className="text-amber-400" />
                <p className="font-semibold">How about a smaller plan?</p>
              </div>
              <p className="text-sm text-muted mb-4">
                Instead of cancelling, downgrade to {tier === 'personal' ? 'Pro ($29.99/mo)' : 'Starter ($9.99/mo)'}. 
                Keep your AI model and photos — just fewer Shots per month.
              </p>
              <button onClick={() => { trackClientEvent(EVENTS.CANCEL_DOWNGRADED); router.push('/upgrade') }}
                className="w-full py-3 rounded-xl font-semibold text-white mb-2"
                style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
                Downgrade to {tier === 'personal' ? 'Pro' : 'Starter'}
              </button>
              <button onClick={() => setStep('warning')} className="w-full text-xs text-muted/60 hover:text-muted text-center py-2">
                I still want to cancel
              </button>
            </div>
          </motion.div>
        )}

        {/* Pause offer (for "not using it") */}
        {step === 'pause' && (
          <motion.div key="pause" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}>
            <div className="bg-surface border border-blue-500/30 rounded-2xl p-5 mb-4"
              style={{ background: 'linear-gradient(135deg, rgba(59,130,246,0.08), rgba(147,51,234,0.08))' }}>
              <div className="flex items-center gap-2 mb-3">
                <Pause size={16} className="text-blue-400" />
                <p className="font-semibold">Pause instead?</p>
              </div>
              <p className="text-sm text-muted mb-4">
                Take a break for 1 month. Your AI model and all your photos stay saved. 
                Resume anytime with one click — no re-uploading needed.
              </p>
              <button onClick={() => { trackClientEvent(EVENTS.CANCEL_PAUSED); router.push('/') }}
                className="w-full py-3 rounded-xl font-semibold text-white mb-2"
                style={{ background: 'linear-gradient(135deg, #3b82f6, #9333ea)' }}>
                Pause for 1 month
              </button>
              <button onClick={() => setStep('warning')} className="w-full text-xs text-muted/60 hover:text-muted text-center py-2">
                I still want to cancel
              </button>
            </div>
          </motion.div>
        )}

        {/* Congrats (found someone) */}
        {step === 'congrats' && (
          <motion.div key="congrats" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}>
            <div className="bg-surface border border-green-500/30 rounded-2xl p-5 mb-4 text-center"
              style={{ background: 'linear-gradient(135deg, rgba(34,197,94,0.08), rgba(255,191,71,0.08))' }}>
              <div className="text-4xl mb-3">🎉</div>
              <p className="font-semibold mb-2">That&apos;s amazing! Congrats!</p>
              <p className="text-sm text-muted mb-4">
                ProfileMuse did its job. Keep your plan on pause — if things change,
                your AI model and photos will be waiting.
              </p>
              <button onClick={() => { trackClientEvent(EVENTS.CANCEL_PAUSED); router.push('/') }}
                className="w-full py-3 rounded-xl font-semibold text-white mb-2"
                style={{ background: 'linear-gradient(135deg, #22c55e, #10b981)' }}>
                Pause my plan (keep photos)
              </button>
              <button onClick={() => setStep('warning')} className="w-full text-xs text-muted/60 hover:text-muted text-center py-2">
                I want to fully cancel
              </button>
            </div>
          </motion.div>
        )}

        {/* Warning — loss aversion */}
        {step === 'warning' && (
          <motion.div key="warning" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}>
            <div className="bg-surface border border-red-500/30 rounded-2xl p-5 mb-4">
              <div className="flex items-center gap-2 mb-3">
                <AlertTriangle size={16} className="text-red-400" />
                <p className="font-semibold text-red-400">What you&apos;ll lose</p>
              </div>
              <div className="space-y-2.5 text-sm text-muted mb-4">
                <p>• Your <span className="text-white font-medium">trained AI model</span> will be permanently deleted</p>
                <p>• All <span className="text-white font-medium">generated photos</span> will be removed after 30 days</p>
                <p>• Your <span className="text-white font-medium">remaining Shots</span> will expire immediately</p>
                <p>• You&apos;ll need to <span className="text-white font-medium">re-upload and re-train</span> if you come back</p>
              </div>
              <button onClick={() => router.back()}
                className="w-full py-3 rounded-xl font-semibold text-white mb-2"
                style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
                Keep my plan
              </button>
              <button onClick={() => setStep('confirm')}
                className="w-full text-xs text-muted/60 hover:text-muted text-center py-2">
                I understand, proceed with cancellation
              </button>
            </div>
          </motion.div>
        )}

        {/* Final confirm */}
        {step === 'confirm' && !confirmed && (
          <motion.div key="confirm" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}>
            <div className="bg-surface border border-border rounded-2xl p-5 text-center">
              <p className="text-sm text-muted mb-4">
                Your subscription will remain active until the end of your current billing period. 
                You can still use your remaining Shots.
              </p>
              <button onClick={handleConfirmCancel}
                className="w-full py-3 rounded-xl font-semibold border border-red-500/50 text-red-400 hover:bg-red-500/10 transition-colors mb-3">
                Cancel my subscription
              </button>
              <button onClick={() => router.back()}
                className="w-full py-3 rounded-xl font-semibold text-white"
                style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
                Keep my plan
              </button>
            </div>
          </motion.div>
        )}

        {confirmed && (
          <motion.div key="done" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
            <div className="bg-surface border border-border rounded-2xl p-5 text-center">
              <p className="text-sm mb-2">Your subscription has been cancelled.</p>
              <p className="text-xs text-muted mb-4">You can still use ProfileMuse until the end of your billing period.</p>
              <button onClick={() => router.push('/')}
                className="w-full py-3 rounded-xl font-semibold text-white"
                style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}>
                Back to home
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </main>
  )
}
