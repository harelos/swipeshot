'use client'
import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useSessionStore } from '@/store/sessionStore'

export default function AgeGate() {
  const { ageConfirmed, setAgeConfirmed } = useSessionStore()
  const [checked, setChecked] = useState(false)
  const [shake, setShake] = useState(false)

  if (ageConfirmed) return null

  function handleConfirm() {
    if (!checked) {
      setShake(true)
      setTimeout(() => setShake(false), 600)
      return
    }
    setAgeConfirmed(true)
  }

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        className="fixed inset-0 z-[9999] flex items-center justify-center bg-black/90 backdrop-blur-sm p-4"
      >
        <motion.div
          initial={{ scale: 0.9, opacity: 0, y: 20 }}
          animate={{ scale: 1, opacity: 1, y: 0 }}
          transition={{ type: 'spring', damping: 20 }}
          className="bg-surface border border-border rounded-2xl p-8 max-w-sm w-full text-center"
        >
          <div className="text-4xl mb-4">🔞</div>
          <h2 className="text-xl font-semibold mb-2">Hold up</h2>
          <p className="text-muted text-sm mb-6">
            ProfileMuse is for adults only. You must be 18 or older to use this app.
          </p>

          <motion.label
            animate={shake ? { x: [-6, 6, -6, 6, 0] } : {}}
            transition={{ duration: 0.4 }}
            className="flex items-start gap-3 cursor-pointer mb-6 text-left"
          >
            <input
              type="checkbox"
              checked={checked}
              onChange={(e) => setChecked(e.target.checked)}
              className="mt-0.5 w-5 h-5 accent-accent cursor-pointer flex-shrink-0"
            />
            <span className="text-sm text-muted">
              I confirm I am <span className="text-white font-medium">18 years or older</span> and agree to the{' '}
              <a href="/terms" className="text-accent underline" target="_blank">Terms of Service</a> and{' '}
              <a href="/privacy" className="text-accent underline" target="_blank">Privacy Policy</a>.
            </span>
          </motion.label>

          <button
            onClick={handleConfirm}
            className="w-full py-3 rounded-xl font-semibold text-white transition-all"
            style={{ background: checked ? '#FF4C6A' : '#2A2A2A', color: checked ? 'white' : '#666' }}
          >
            Continue
          </button>
        </motion.div>
      </motion.div>
    </AnimatePresence>
  )
}
