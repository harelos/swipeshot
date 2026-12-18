'use client'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import BeforeAfter from '@/components/BeforeAfter'
import Wordmark from '@/components/Wordmark'
import { useSessionStore } from '@/store/sessionStore'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import { ONBOARDING_VIBES } from '@/lib/vibes'
import { PACKS } from '@/lib/packs'

const STEPS = [
  ['01', 'Who we\'re shooting', 'Two taps: you and the age you want to look your best at.'],
  ['02', 'Pick 3 vibes', 'Golden hour, coffee in the city, a night out. Real places, real light.'],
  ['03', 'Add 4 to 6 selfies', 'We check each one on your phone and tell you which to swap.'],
]

const FAQ = [
  ['Will people know these are AI?', 'Every photo is made by AI from your selfies, and we say so. We aim for natural light, real skin and ordinary places, not a glossy filter. Keep only the photos that look like you.'],
  ['What happens to my selfies?', 'They are used only to make your photos and are deleted within 24 hours of upload. Free previews are deleted after 24 hours; photos from a pack stay 30 days so you can download them again.'],
  ['Is this a subscription?', 'No. The preview is free. Packs are one-time purchases through Google Play, from $9.99.'],
  ['Can I use them on Hinge, Bumble or Tinder?', 'You can download every photo you unlock. Follow each app\'s rules and only use photos that represent you accurately.'],
]

export default function LandingPage() {
  const router = useRouter()
  const { resetSession } = useSessionStore()
  const [open, setOpen] = useState(null)

  useEffect(() => { trackClientEvent(EVENTS.LANDING_VIEW) }, [])

  function start(where) {
    trackClientEvent(EVENTS.LANDING_CTA_CLICK, { where })
    resetSession()
    router.push('/onboard')
  }

  return (
    <main className="landing mx-auto min-h-screen max-w-[560px]">
      <header className="flex h-14 items-center justify-between px-5">
        <Wordmark />
        <a href="#packs" className="text-sm text-muted transition hover:text-ink">Pricing</a>
      </header>

      {/* Hero: headline, slider and one action, all above the fold on a 375 px phone */}
      <section className="hero px-5 pb-8 pt-1">
        <h1 className="serif text-[38px] leading-[1.04] sm:text-[52px]">
          Photos that look like your best day<span className="text-champagne">—</span><em className="text-muted">not like AI</em>
        </h1>
        <BeforeAfter
          before="/landing/before.webp"
          after="/landing/after.webp"
          alt="The same man"
          className="hero-slider mt-5 h-[clamp(260px,47dvh,520px)] w-full"
          onFirstDrag={() => trackClientEvent(EVENTS.SLIDER_DRAG)}
        />
        <button onClick={() => start('hero')} className="hero-cta btn-primary mt-5 w-full" data-testid="cta-hero">
          Create My Free Preview
        </button>
        <div className="hero-notes">
          <p className="mt-3 text-center text-xs text-muted">Free preview · No account · Selfies deleted within 24 hours</p>
          <p className="mt-1 text-center text-xs text-faint">Example: an AI-generated person, not a customer.</p>
        </div>
      </section>

      <section className="border-t border-line px-5 py-12">
        <p className="eyebrow">How it works</p>
        <h2 className="serif mt-2 text-[32px] leading-tight">Three taps, then we shoot.</h2>
        <ol className="mt-6 space-y-3">
          {STEPS.map(([n, t, d]) => (
            <li key={n} className="card flex gap-4 p-5">
              <span className="serif text-[22px] leading-none text-champagne">{n}</span>
              <div>
                <p className="font-medium">{t}</p>
                <p className="mt-1 text-sm text-muted">{d}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section className="border-t border-line py-12">
        <div className="px-5">
          <p className="eyebrow">The vibes</p>
          <h2 className="serif mt-2 text-[32px] leading-tight">Where your photos happen.</h2>
        </div>
        <div className="no-scrollbar mt-6 flex snap-x gap-3 overflow-x-auto px-5 pb-1" tabIndex={0} role="region" aria-label="Photo vibes">
          {ONBOARDING_VIBES.map((v) => (
            <figure key={v.id} className="relative h-[220px] w-[160px] shrink-0 snap-start overflow-hidden rounded-2xl border border-line">
              <img src={`/vibes/${v.id}.webp`} alt="" className="h-full w-full object-cover" loading="lazy" />
              <figcaption className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 to-transparent px-3 pb-3 pt-10 text-sm font-medium">{v.label}</figcaption>
            </figure>
          ))}
        </div>
      </section>

      <section id="packs" className="border-t border-line px-5 py-12">
        <p className="eyebrow">One-time packs · No subscription</p>
        <h2 className="serif mt-2 text-[32px] leading-tight">See yourself first. Pay once if you love it.</h2>
        <div className="mt-6 divide-y divide-white/[0.08] overflow-hidden rounded-2xl border border-line">
          {Object.values(PACKS).map((p) => (
            <div key={p.id} className="flex items-baseline justify-between gap-4 bg-surface px-5 py-4">
              <div>
                <p className="font-medium">{p.name}{p.popular && <span className="ml-2 align-middle text-xs text-champagne">Most popular</span>}</p>
                <p className="text-sm text-muted">{p.photos} photos · {p.vibeCount} vibes{p.bios ? ' · bio & prompts' : ''}</p>
              </div>
              <p className="serif text-[24px]">{p.listPrice}</p>
            </div>
          ))}
        </div>
        <button onClick={() => start('packs')} className="btn-primary mt-6 w-full">Create My Free Preview</button>
      </section>

      <section className="border-t border-line px-5 py-12">
        <h2 className="serif text-[32px] leading-tight">Questions</h2>
        <div className="mt-5 space-y-2">
          {FAQ.map(([q, a], i) => (
            <div key={q} className="card overflow-hidden">
              <button onClick={() => setOpen(open === i ? null : i)} aria-expanded={open === i} className="flex min-h-[56px] w-full items-center justify-between gap-3 px-5 text-left">
                <span className="font-medium">{q}</span>
                <span className={`text-muted transition ${open === i ? 'rotate-45' : ''}`} aria-hidden="true">+</span>
              </button>
              {open === i && <p className="px-5 pb-5 text-sm text-muted">{a}</p>}
            </div>
          ))}
        </div>
      </section>

      <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-5 py-6 pb-safe">
        <span className="text-xs text-faint">© 2026 ProfileMuse · 18+ only</span>
        <nav className="flex gap-5">
          <a href="/privacy" className="text-xs text-muted hover:text-ink">Privacy</a>
          <a href="/terms" className="text-xs text-muted hover:text-ink">Terms</a>
          <a href="/child-safety" className="text-xs text-muted hover:text-ink">Child safety</a>
        </nav>
      </footer>
    </main>
  )
}
