'use client'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowRight, Sparkles, Shield, Zap, Camera, MessageCircle, ImageIcon, ChevronDown } from 'lucide-react'
import AgeGate from '@/components/AgeGate'
import { useSessionStore } from '@/store/sessionStore'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

const OBJECTIONS = [
  {
    q: 'Will people know these are AI?',
    a: 'ProfileMuse creates AI-generated images from the reference photos and preferences you share. Review every result and only use photos that accurately represent you.',
  },
  {
    q: 'What if my photos suck?',
    a: 'That\'s literally the point. Drop a few decent selfies and ProfileMuse turns them into photos you\'d actually want on your profile. No photographer needed.',
  },
  {
    q: 'Is my data safe?',
    a: 'Your photos are used only to create your requested results. Read our privacy policy for data handling and deletion requests.',
  },
  {
    q: 'How is this different from other AI photo apps?',
    a: 'ProfileMuse starts with your reference photos, then uses your answers about your interests and preferred style to guide the photo concepts.',
  },
  {
    q: 'Can I use these on Tinder/Hinge/Bumble?',
    a: 'You can download photos you create. Before using any photo on a third-party service, make sure it follows that service\'s rules and accurately represents you.',
  },
]

export default function LandingPage() {
  const router = useRouter()
  const { ageConfirmed, resetSession } = useSessionStore()
  const [openFaq, setOpenFaq] = useState(null)

  useEffect(() => { trackClientEvent(EVENTS.LANDING_VIEW) }, [])

  function handleStart() {
    trackClientEvent(EVENTS.LANDING_CTA_CLICK)
    resetSession()
    router.push('/onboard/upload')
  }

  return (
    <>
      <AgeGate />
      <main className="min-h-screen flex flex-col">
        {/* Nav */}
        <nav className="flex items-center justify-between px-5 py-4 border-b border-border">
          <span className="font-bold text-lg tracking-tight">
            Profile<span style={{ color: '#FF4C6A' }}>Muse</span>
          </span>
          <button
            onClick={handleStart}
            className="text-sm font-medium px-4 py-1.5 rounded-full transition-all hover:scale-105"
            style={{ background: '#FF4C6A', color: '#fff' }}
          >
            Try free
          </button>
        </nav>

        {/* Hero — Desire-driven (Cashvertising: Sexual companionship + Social approval) */}
        <section className="flex-1 flex flex-col items-center justify-center px-5 py-14 text-center">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6 }}
          >
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full border border-accent/30 bg-accent/10 text-accent text-xs font-medium mb-5">
              <Sparkles size={12} />
              No photographer. No awkward posing. No waiting.
            </div>

            <h1 className="text-4xl sm:text-5xl font-bold leading-[1.1] mb-4 max-w-md mx-auto">
              Your next profile photo can{' '}
              <span style={{ color: '#FF4C6A' }}>feel more like you</span>
            </h1>

            <p className="text-muted text-base max-w-sm mx-auto mb-8 leading-relaxed">
              Turn a few reference selfies and your own style into fresh,
              AI-generated dating profile photos.
            </p>

            <button
              onClick={handleStart}
              disabled={!ageConfirmed}
              className="inline-flex items-center gap-2 px-8 py-4 rounded-2xl font-semibold text-white text-base transition-all hover:scale-105 active:scale-95 disabled:opacity-40 shadow-lg shadow-accent/20"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
            >
              Create a free photo
              <ArrowRight size={18} />
            </button>

            <p className="text-muted text-xs mt-3">Start with a free photo · No account needed</p>
          </motion.div>

          {/* Product reassurance */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.4 }}
            className="flex items-center gap-4 mt-10"
          >
            <p className="text-muted text-xs text-left">
              Built around your reference selfies, interests, and preferred vibe.
            </p>
          </motion.div>
        </section>

        {/* The real problem — emotional pain (Cashvertising: Fear of rejection + Desire for companionship) */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto">
            <h2 className="text-center text-lg font-bold mb-2">
              A profile photo should show more than a selfie
            </h2>
            <p className="text-center text-muted text-sm mb-6">
              Create a few new options, then choose the ones that feel accurate to you.
            </p>
            <div className="space-y-3">
              {[
                { icon: <Camera size={16} className="text-red-400" />, stat: 'Your reference photos', text: 'Start with the selfies that look like you.' },
                { icon: <MessageCircle size={16} className="text-amber-400" />, stat: 'Your preferences', text: 'Tell Pixel about your interests and desired style.' },
                { icon: <ImageIcon size={16} className="text-blue-400" />, stat: 'Your selection', text: 'Review fresh photo options and keep the ones you like.' },
              ].map((point, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.5 + i * 0.1 }}
                  className="flex items-center gap-4 bg-surface border border-border rounded-2xl px-4 py-3"
                >
                  <div className="w-9 h-9 rounded-xl flex items-center justify-center bg-surface border border-border shrink-0">
                    {point.icon}
                  </div>
                  <div>
                    <span className="text-white font-bold text-lg">{point.stat}</span>
                    <p className="text-muted text-xs">{point.text}</p>
                  </div>
                </motion.div>
              ))}
            </div>
          </div>
        </section>

        {/* Two ways to make new profile photos */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto">
            <h2 className="text-center text-lg font-bold mb-2">
              Two ways to make a profile photo
            </h2>
            <p className="text-center text-muted text-sm mb-6">
              Choose the process that fits your time and comfort.
            </p>
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-surface border border-red-500/20 rounded-2xl p-4 space-y-3">
                <p className="text-xs font-semibold text-red-400 uppercase tracking-wider">Photographer</p>
                {[
                  { icon: <Camera size={12} />, text: 'Plan a session and location' },
                  { icon: <Camera size={12} />, text: 'Coordinate availability' },
                  { icon: <Camera size={12} />, text: 'Pose in front of a camera' },
                  { icon: <Camera size={12} />, text: 'Weather-dependent' },
                ].map((item, i) => (
                  <div key={i} className="flex items-start gap-2 text-xs text-muted">
                    <span className="text-red-400 mt-0.5 shrink-0">{item.icon}</span>
                    <span>{item.text}</span>
                  </div>
                ))}
              </div>
              <div className="bg-surface border border-green-500/20 rounded-2xl p-4 space-y-3">
                <p className="text-xs font-semibold text-green-400 uppercase tracking-wider">ProfileMuse</p>
                {[
                  { icon: <Camera size={12} />, text: 'Use your own reference selfies' },
                  { icon: <MessageCircle size={12} />, text: 'Set the vibe in a short chat' },
                  { icon: <Shield size={12} />, text: 'Review before you download' },
                  { icon: <Sparkles size={12} />, text: 'Choose a plan in the app when needed' },
                ].map((item, i) => (
                  <div key={i} className="flex items-start gap-2 text-xs text-white/80">
                    <span className="text-green-400 mt-0.5 shrink-0">{item.icon}</span>
                    <span>{item.text}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* How it works */}
        <section className="px-5 pb-12">
          <h2 className="text-center text-sm font-medium text-muted uppercase tracking-widest mb-8">
            Three steps, made personal
          </h2>
          <div className="space-y-3 max-w-sm mx-auto">
            {[
              { icon: <Camera size={18} />, title: 'Upload selfies', desc: 'Any 3–6 photos of your face. The AI learns what you actually look like.' },
              { icon: <MessageCircle size={18} />, title: 'Quick chat with Pixel', desc: 'Your hobbies, vibe, travel — so your photos feel like you, not a stock image.' },
              { icon: <ImageIcon size={18} />, title: 'Review your photos', desc: 'Choose the generated photos that feel accurate to you, then download the ones you keep.' },
            ].map((item, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.2 + i * 0.1 }}
                className="flex gap-4 bg-surface rounded-2xl p-4 border border-border items-start"
              >
                <div className="w-9 h-9 rounded-xl flex items-center justify-center flex-shrink-0 mt-0.5"
                  style={{ background: 'rgba(255,76,106,0.12)', color: '#FF4C6A' }}>
                  {item.icon}
                </div>
                <div>
                  <div className="flex items-center gap-2 mb-0.5">
                    <span className="font-medium text-sm">{item.title}</span>
                  </div>
                  <p className="text-muted text-xs leading-relaxed">{item.desc}</p>
                </div>
              </motion.div>
            ))}
          </div>

          {/* Second CTA */}
          <div className="text-center mt-8">
            <button
              onClick={handleStart}
              disabled={!ageConfirmed}
              className="inline-flex items-center gap-2 px-7 py-3.5 rounded-2xl font-semibold text-white text-sm transition-all hover:scale-105 active:scale-95 disabled:opacity-40"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
            >
              Try it free <ArrowRight size={16} />
            </button>
          </div>
        </section>

        {/* Emotional close — desire for connection */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto">
            <h2 className="text-center text-lg font-bold mb-2">
              You deserve to be seen
            </h2>
            <p className="text-center text-muted text-sm mb-6 leading-relaxed">
              Your dating profile can start with photos that better reflect your own personality and style.
            </p>
            <div className="space-y-3">
              {[
                { icon: '📷', title: 'Your reference photos', desc: 'Upload photos of yourself to guide the experience.' },
                { icon: '💬', title: 'Your preferences', desc: 'A short chat captures the vibe, hobbies, and style you want to explore.' },
                { icon: '✨', title: 'Your choice', desc: 'Look through the results and keep only the photos that feel right to you.' },
              ].map((item, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.1 * i }}
                  className="bg-surface border border-border rounded-2xl p-4 flex gap-3"
                >
                  <span className="text-2xl flex-shrink-0">{item.icon}</span>
                  <div>
                    <p className="font-medium text-sm mb-0.5">{item.title}</p>
                    <p className="text-muted text-xs leading-relaxed">{item.desc}</p>
                  </div>
                </motion.div>
              ))}
            </div>
          </div>
        </section>

        {/* FAQ / Objection handling */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto space-y-2">
            {OBJECTIONS.map((item, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.3 + i * 0.08 }}
                className="bg-surface border border-border rounded-2xl overflow-hidden"
              >
                <button
                  onClick={() => setOpenFaq(openFaq === i ? null : i)}
                  className="w-full flex items-center justify-between px-4 py-3 text-left"
                >
                  <span className="text-sm font-medium">{item.q}</span>
                  <ChevronDown
                    size={16}
                    className={`text-muted transition-transform flex-shrink-0 ml-2 ${openFaq === i ? 'rotate-180' : ''}`}
                  />
                </button>
                {openFaq === i && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    className="px-4 pb-3"
                  >
                    <p className="text-xs text-muted leading-relaxed">{item.a}</p>
                  </motion.div>
                )}
              </motion.div>
            ))}
          </div>
        </section>

        {/* Final CTA */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto rounded-2xl p-6 text-center"
            style={{ background: 'linear-gradient(135deg, rgba(255,76,106,0.12), rgba(255,112,67,0.12))', border: '1px solid rgba(255,76,106,0.25)' }}>
            <h2 className="font-bold text-lg mb-2">Make your next photo feel more personal</h2>
            <p className="text-muted text-sm mb-4">
              Try a free photo with your own reference selfies and preferences.
            </p>
            <button
              onClick={handleStart}
              disabled={!ageConfirmed}
              className="inline-flex items-center gap-2 px-8 py-3.5 rounded-2xl font-semibold text-white text-sm transition-all hover:scale-105 active:scale-95 disabled:opacity-40 shadow-lg shadow-accent/20"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
            >
              Get my free photo <ArrowRight size={16} />
            </button>
          </div>
        </section>

        {/* Trust row */}
        <section className="border-t border-border px-5 py-6">
          <div className="flex items-center justify-center gap-6 flex-wrap">
            {[
              { icon: <Shield size={14} />, text: 'Private photo storage' },
              { icon: <Zap size={14} />, text: 'AI-generated photo options' },
              { icon: <span className="text-xs">🔒</span>, text: 'Never used for training' },
            ].map((item, i) => (
              <div key={i} className="flex items-center gap-1.5 text-muted text-xs">
                {item.icon}
                {item.text}
              </div>
            ))}
          </div>
        </section>

        {/* Footer */}
        <footer className="border-t border-border px-5 py-4 flex items-center justify-between">
          <span className="text-xs text-muted">© 2026 ProfileMuse</span>
          <div className="flex gap-4">
            <a href="/privacy" className="text-xs text-muted hover:text-white transition-colors">Privacy</a>
            <a href="/terms" className="text-xs text-muted hover:text-white transition-colors">Terms</a>
          </div>
        </footer>
      </main>
    </>
  )
}
