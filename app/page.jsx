'use client'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { motion } from 'framer-motion'
import { ArrowRight, Sparkles, Shield, Zap, Camera, MessageCircle, ImageIcon, ChevronDown, Clock, DollarSign, Frown, Heart, Star, Users } from 'lucide-react'
import AgeGate from '@/components/AgeGate'
import { useSessionStore } from '@/store/sessionStore'
import { trackClientEvent, EVENTS } from '@/lib/analytics'

const OBJECTIONS = [
  {
    q: 'Will people know these are AI?',
    a: 'No. SwipeShot uses face-identity technology that preserves your real features. The result looks like a friend took a great photo of you — not something a computer generated.',
  },
  {
    q: 'What if my photos suck?',
    a: 'That\'s literally the point. Drop a few decent selfies and SwipeShot turns them into photos you\'d actually want on your profile. No photographer needed.',
  },
  {
    q: 'Is my data safe?',
    a: 'Your photos are deleted within 24 hours. We never use your images for training. Read our privacy policy for full details.',
  },
  {
    q: 'How is this different from other AI photo apps?',
    a: 'Most AI photo apps make you look like a different person. SwipeShot preserves YOUR face and builds scenes around your actual personality and hobbies — so you look like you on your best day.',
  },
  {
    q: 'Can I use these on Tinder/Hinge/Bumble?',
    a: 'Yes. The photos are yours to use anywhere. They look like real lifestyle photos, not AI art. People use them on all major dating apps.',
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
            Swipe<span style={{ color: '#FF4C6A' }}>Shot</span>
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
              The matches you deserve are{' '}
              <span style={{ color: '#FF4C6A' }}>one photo away</span>
            </h1>

            <p className="text-muted text-base max-w-sm mx-auto mb-8 leading-relaxed">
              You&apos;re not ugly. Your photos are. Drop a selfie, get dating
              photos that make people stop mid-swipe — in 3 minutes.
            </p>

            <button
              onClick={handleStart}
              disabled={!ageConfirmed}
              className="inline-flex items-center gap-2 px-8 py-4 rounded-2xl font-semibold text-white text-base transition-all hover:scale-105 active:scale-95 disabled:opacity-40 shadow-lg shadow-accent/20"
              style={{ background: 'linear-gradient(135deg, #FF4C6A, #ff7043)' }}
            >
              See what you could look like — free
              <ArrowRight size={18} />
            </button>

            <p className="text-muted text-xs mt-3">1 free photo · No account needed · Ready in 3 min</p>
          </motion.div>

          {/* Social proof */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.4 }}
            className="flex items-center gap-4 mt-10"
          >
            <div className="flex -space-x-2">
              {['😊','🙂','😎','🤩','😄'].map((e, i) => (
                <div key={i} className="w-7 h-7 rounded-full bg-surface border-2 border-bg flex items-center justify-center text-sm">{e}</div>
              ))}
            </div>
            <p className="text-muted text-xs text-left">
              <span className="text-white font-medium">2,300+ people</span> made photos this week
            </p>
          </motion.div>
        </section>

        {/* The real problem — emotional pain (Cashvertising: Fear of rejection + Desire for companionship) */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto">
            <h2 className="text-center text-lg font-bold mb-2">
              Your profile is costing you dates
            </h2>
            <p className="text-center text-muted text-sm mb-6">
              Every day your profile has bad photos, you&apos;re being swiped left by people who would have liked you.
            </p>
            <div className="space-y-3">
              {[
                { icon: <Heart size={16} className="text-red-400" />, stat: '80%', text: 'of swipe decisions happen in the first photo. One shot. That\'s it.' },
                { icon: <Users size={16} className="text-amber-400" />, stat: '64%', text: 'of men say they don\'t have enough good photos of themselves.' },
                { icon: <Star size={16} className="text-blue-400" />, stat: '3×', text: 'more matches when using high-quality lifestyle photos vs. selfies.' },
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

        {/* Photographer comparison — value anchor */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto">
            <h2 className="text-center text-lg font-bold mb-2">
              The old way vs. the new way
            </h2>
            <p className="text-center text-muted text-sm mb-6">
              Hiring a photographer works — but at what cost?
            </p>
            <div className="grid grid-cols-2 gap-3">
              <div className="bg-surface border border-red-500/20 rounded-2xl p-4 space-y-3">
                <p className="text-xs font-semibold text-red-400 uppercase tracking-wider">Photographer</p>
                {[
                  { icon: <DollarSign size={12} />, text: '$200–$500 per session' },
                  { icon: <Clock size={12} />, text: '2–3 weeks for edits' },
                  { icon: <Frown size={12} />, text: 'Awkward public posing' },
                  { icon: <Camera size={12} />, text: 'Weather-dependent' },
                ].map((item, i) => (
                  <div key={i} className="flex items-start gap-2 text-xs text-muted">
                    <span className="text-red-400 mt-0.5 shrink-0">{item.icon}</span>
                    <span>{item.text}</span>
                  </div>
                ))}
              </div>
              <div className="bg-surface border border-green-500/20 rounded-2xl p-4 space-y-3">
                <p className="text-xs font-semibold text-green-400 uppercase tracking-wider">SwipeShot</p>
                {[
                  { icon: <DollarSign size={12} />, text: 'From $9.99/month' },
                  { icon: <Zap size={12} />, text: 'Ready in 3 minutes' },
                  { icon: <Shield size={12} />, text: 'From your couch' },
                  { icon: <Sparkles size={12} />, text: 'Unlimited retakes' },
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
            3 minutes. 3 steps. Done.
          </h2>
          <div className="space-y-3 max-w-sm mx-auto">
            {[
              { icon: <Camera size={18} />, title: 'Upload selfies', desc: 'Any 3–6 photos of your face. The AI learns what you actually look like.' },
              { icon: <MessageCircle size={18} />, title: 'Quick chat with Pixel', desc: 'Your hobbies, vibe, travel — so your photos feel like you, not a stock image.' },
              { icon: <ImageIcon size={18} />, title: 'Get your photos', desc: 'Lifestyle shots that look real. Download and use on Tinder, Hinge, Bumble — anywhere.' },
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
              The right person is out there swiping right now. They&apos;d love you — 
              if they could just see the real you. SwipeShot shows them.
            </p>
            <div className="space-y-3">
              {[
                { icon: '🧬', title: 'Your real face', desc: 'Not a deepfake. Not a filter. The AI preserves YOUR features in every photo.' },
                { icon: '🎭', title: 'Your real personality', desc: 'An AI chat learns your vibe, hobbies, and energy — then builds scenes that match who you actually are.' },
                { icon: '📷', title: 'Pro-grade quality', desc: 'Studio-quality lighting, composition, and style. Looks like a friend who happens to be a photographer.' },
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

        {/* Final CTA — urgency + desire */}
        <section className="px-5 pb-10">
          <div className="max-w-sm mx-auto rounded-2xl p-6 text-center"
            style={{ background: 'linear-gradient(135deg, rgba(255,76,106,0.12), rgba(255,112,67,0.12))', border: '1px solid rgba(255,76,106,0.25)' }}>
            <h2 className="font-bold text-lg mb-2">Every day you wait is matches lost</h2>
            <p className="text-muted text-sm mb-4">
              Try your free photo. 3 minutes. No credit card. See the difference yourself.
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
              { icon: <Shield size={14} />, text: 'Deleted after 24h' },
              { icon: <Zap size={14} />, text: 'Ready in ~3 min' },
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
          <span className="text-xs text-muted">© 2025 SwipeShot</span>
          <div className="flex gap-4">
            <a href="/privacy" className="text-xs text-muted hover:text-white transition-colors">Privacy</a>
            <a href="/terms" className="text-xs text-muted hover:text-white transition-colors">Terms</a>
          </div>
        </footer>
      </main>
    </>
  )
}
