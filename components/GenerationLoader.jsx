'use client'
import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

// Phase 1: cold start messaging (0-20s) — Replicate warms up the GPU
const COLD_START_MESSAGES = [
  'Warming up… first one takes about 20 seconds',
  'Analyzing your uploads...',
  'Getting the lighting ready…',
  'Loading face recognition models…',
]

// Phase 2: active generation (20s+)
const GENERATION_MESSAGES = [
  'Studying your face structure…',
  'Matching scenes to your hobbies…',
  'Setting up the lighting…',
  'Composing the shot…',
  'Capturing the moment…',
  'Developing the film…',
  'Adding finishing touches…',
  'Almost done…',
]

export default function GenerationLoader({ isPremium }) {
  const [elapsed, setElapsed] = useState(0)
  const [msgIdx, setMsgIdx] = useState(0)
  const [phase, setPhase] = useState('cold') // 'cold' | 'generating'
  const total = isPremium ? 12 : 3
  // cold start ~20s + ~15s per image
  const estSeconds = 20 + total * 15

  useEffect(() => {
    // Elapsed timer — drives progress bar honestly
    const ticker = setInterval(() => {
      setElapsed(s => {
        const next = s + 1
        if (next >= 20 && phase === 'cold') setPhase('generating')
        return next
      })
    }, 1000)

    // Message rotator
    const messages = phase === 'cold' ? COLD_START_MESSAGES : GENERATION_MESSAGES
    const msgTimer = setInterval(() => {
      setMsgIdx(i => (i + 1) % messages.length)
    }, 3500)

    return () => { clearInterval(ticker); clearInterval(msgTimer) }
  }, [phase])

  const progress = Math.min((elapsed / estSeconds) * 100, 92) // cap at 92% until done
  const messages = phase === 'cold' ? COLD_START_MESSAGES : GENERATION_MESSAGES
  const remaining = Math.max(0, estSeconds - elapsed)

  return (
    <div className="flex flex-col items-center justify-center min-h-screen px-6 text-center">
      {/* Animated camera */}
      <motion.div
        animate={{ scale: [1, 1.05, 1] }}
        transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
        className="mb-8 relative"
      >
        <div className="w-24 h-24 rounded-full flex items-center justify-center text-5xl"
          style={{ background: 'linear-gradient(135deg, rgba(255,76,106,0.15), rgba(255,76,106,0.3))' }}>
          📸
        </div>
        {[1, 2, 3].map(i => (
          <motion.div key={i} className="absolute inset-0 rounded-full border border-accent/30"
            animate={{ scale: [1, 1.8 + i * 0.3], opacity: [0.4, 0] }}
            transition={{ duration: 2, repeat: Infinity, delay: i * 0.4, ease: 'easeOut' }}
          />
        ))}
      </motion.div>

      {/* Cold start banner — only shows in first 20s */}
      <AnimatePresence>
        {phase === 'cold' && (
          <motion.div initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            className="mb-4 px-3 py-1.5 rounded-full text-xs border border-border text-muted">
            First run takes ~20s to warm up — normal ✓
          </motion.div>
        )}
      </AnimatePresence>

      {/* Rotating message */}
      <div className="h-8 mb-6 overflow-hidden">
        <AnimatePresence mode="wait">
          <motion.p key={`${phase}-${msgIdx}`}
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
            className="text-lg font-medium">
            {messages[msgIdx % messages.length]}
          </motion.p>
        </AnimatePresence>
      </div>

      {/* Progress bar */}
      <div className="w-full max-w-xs mb-3">
        <div className="h-1.5 bg-surface rounded-full overflow-hidden">
          <motion.div className="h-full rounded-full"
            style={{ background: 'linear-gradient(90deg, #FF4C6A, #ff7043)' }}
            animate={{ width: `${progress}%` }}
            transition={{ duration: 1, ease: 'easeOut' }}
          />
        </div>
      </div>

      <p className="text-muted text-sm">
        {progress < 15
          ? 'Cold start — hang tight, this is the slow part…'
          : `Generating ${total} photos · ~${Math.ceil((estSeconds * (1 - progress / 100)))}s left`
        }
      </p>

      {isPremium && phase === 'generating' && (
        <p className="text-xs text-muted mt-4 max-w-xs opacity-60">
          Premium uses full-detail prompts. Worth the wait.
        </p>
      )}
    </div>
  )
}
