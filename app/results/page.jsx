'use client'
import { Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { AnimatePresence, motion } from 'framer-motion'
import toast from 'react-hot-toast'
import Wordmark from '@/components/Wordmark'
import PhotoCard, { AiBadge, LockGlyph } from '@/components/PhotoCard'
import { apiFetch } from '@/lib/apiFetch'
import { getPurchaseStatus } from '@/lib/playBillingClient'
import { ADDONS, PACKS } from '@/lib/packs'
import { vibeById } from '@/lib/vibes'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

const vibeLabel = (id) => vibeById(id)?.label || ''
const when = (iso) => {
  try { return new Date(iso).toLocaleString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' }) } catch { return '' }
}

async function download(photo, n) {
  trackClientEvent(EVENTS.PHOTO_DOWNLOAD, { photoId: photo.id })
  try {
    const blob = await (await fetch(photo.url)).blob()
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `profilemuse-${n}.jpg`
    document.body.appendChild(a); a.click(); a.remove()
    setTimeout(() => URL.revokeObjectURL(a.href), 4000)
  } catch {
    window.open(photo.url, '_blank', 'noopener')
  }
}

function Viewer({ photo, index, onClose, canRegen, onRegen, sessionId, readOnly }) {
  const [reported, setReported] = useState(false)
  async function report() {
    const r = await apiFetch('/api/report', { method: 'POST', body: JSON.stringify({ sessionId, contentType: 'photo', contentId: photo.id, reason: 'User reported' }) })
    if (r.ok) { setReported(true); toast.success("Reported. We'll review it.") } else toast.error("Couldn't send the report. Try again.")
  }
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
      className="fixed inset-0 z-50 flex flex-col bg-obsidian/95 backdrop-blur-sm" role="dialog" aria-modal="true" aria-label="Photo">
      <div className="flex h-14 items-center justify-between px-3">
        <span className="px-2 text-sm text-muted">{vibeLabel(photo.vibe)}</span>
        <button onClick={onClose} aria-label="Close" className="flex h-12 w-12 items-center justify-center rounded-full text-ink">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
        </button>
      </div>
      <div className="relative mx-auto flex min-h-0 w-full max-w-[560px] flex-1 items-center justify-center px-4">
        <div className="relative max-h-full">
          <img src={photo.url} alt={`Photo ${index + 1}`} className="max-h-[calc(100dvh-180px)] w-auto rounded-2xl object-contain" />
          <AiBadge />
        </div>
      </div>
      <div className="mx-auto grid w-full max-w-[560px] grid-cols-3 gap-2 px-4 pb-safe pt-3">
        <button onClick={() => download(photo, index + 1)} className="btn-primary col-span-1 px-3 text-[15px]">Save</button>
        <button onClick={() => onRegen(photo)} disabled={!canRegen || readOnly} className="btn-ghost px-3">New take</button>
        <button onClick={report} disabled={reported || readOnly} className="btn-ghost px-3">{reported ? 'Reported' : 'Report'}</button>
      </div>
    </motion.div>
  )
}

function EmailCard({ sessionId, expiresAt }) {
  const [open, setOpen] = useState(false)
  const [email, setEmail] = useState('')
  const [state, setState] = useState('idle')
  async function send(e) {
    e.preventDefault()
    setState('sending')
    const r = await apiFetch('/api/register', { method: 'POST', body: JSON.stringify({ email, sessionId }) })
    const d = await r.json().catch(() => ({}))
    if (!r.ok) { toast.error(d.error || 'Could not send. Try again.'); setState('idle'); return }
    trackClientEvent(EVENTS.EMAIL_LINK_SENT, { sessionId })
    setState('sent')
  }
  if (state === 'sent') return <p className="card mt-6 p-4 text-sm text-muted" data-testid="email-sent">Sent. The link opens these photos until {when(expiresAt)}.</p>
  return (
    <div className="card mt-6 p-4" data-testid="email-card">
      {!open ? (
        <button onClick={() => setOpen(true)} className="flex min-h-[44px] w-full items-center justify-between text-left">
          <span>
            <span className="block text-[15px] text-ink">Email me my download link</span>
            <span className="block text-[13px] text-muted">Optional. Open them later on any device.</span>
          </span>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true" className="text-muted"><path d="M9 5l7 7-7 7" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" /></svg>
        </button>
      ) : (
        <form onSubmit={send} className="flex gap-2">
          <label className="sr-only" htmlFor="email">Email</label>
          <input id="email" type="email" inputMode="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@email.com"
            className="min-h-[48px] min-w-0 flex-1 rounded-xl border border-line bg-obsidian px-3 text-[16px] text-ink placeholder:text-faint focus:border-champagne focus:outline-none" />
          <button type="submit" disabled={state === 'sending'} className="btn-ghost shrink-0 px-4">{state === 'sending' ? 'Sending…' : 'Send'}</button>
        </form>
      )}
    </div>
  )
}

function CopyButton({ text }) {
  const [done, setDone] = useState(false)
  return (
    <button onClick={async () => { try { await navigator.clipboard.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500) } catch { toast.error('Copy did not work. Long-press the text instead.') } }}
      className="min-h-[40px] shrink-0 rounded-lg px-3 text-[13px] text-champagne">{done ? 'Copied' : 'Copy'}</button>
  )
}

function ProfileKit({ sessionId, photos }) {
  const [kit, setKit] = useState(null)
  const [busy, setBusy] = useState(false)
  async function load() {
    setBusy(true)
    const r = await apiFetch('/api/bio', { method: 'POST', body: JSON.stringify({ sessionId }) })
    const d = await r.json().catch(() => ({}))
    setBusy(false)
    if (!r.ok) { toast.error(d.error || 'Could not write it. Try again.'); return }
    setKit(d)
  }
  const byId = new Map(photos.map((p) => [p.id, p]))
  const ordered = (kit?.order || []).map((id) => byId.get(id)).filter(Boolean).slice(0, 6)
  return (
    <section className="mt-10" data-testid="profile-kit">
      <p className="eyebrow">Your profile kit</p>
      <h2 className="serif mt-2 text-[30px] leading-tight">Bio, prompts and the order to post them.</h2>
      {!kit ? (
        <button onClick={load} disabled={busy} className="btn-ghost mt-4 w-full">{busy ? 'Writing…' : 'Write my bio and prompts'}</button>
      ) : (
        <div className="mt-5 space-y-6">
          {ordered.length > 0 && (
            <div>
              <p className="text-sm text-muted">Post them in this order. A clear solo photo first, then range.</p>
              <div className="no-scrollbar -mx-5 mt-3 flex gap-2 overflow-x-auto px-5" tabIndex={0} role="region" aria-label="Recommended photo order">
                {ordered.map((p, i) => (
                  <div key={p.id} className="relative w-[96px] shrink-0">
                    <img src={p.url} alt="" className="aspect-[4/5] w-full rounded-xl object-cover" />
                    <span className="absolute left-1.5 top-1.5 flex h-7 w-7 items-center justify-center rounded-full bg-champagne text-[13px] font-semibold text-obsidian">{i + 1}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
          <div className="space-y-2">
            {(kit.bios || []).map((b) => (
              <div key={b.style} className="card p-4">
                <div className="flex items-center justify-between"><span className="eyebrow">{b.style} bio</span><CopyButton text={b.text} /></div>
                <p className="mt-1 text-[15px] leading-relaxed">{b.text}</p>
              </div>
            ))}
          </div>
          <div className="space-y-2">
            {(kit.prompts || []).map((p, i) => (
              <div key={i} className="card p-4">
                <div className="flex items-center justify-between"><span className="text-[13px] text-muted">{p.app} · {p.prompt}</span><CopyButton text={p.answer} /></div>
                <p className="mt-1 text-[15px] leading-relaxed">{p.answer}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

function ResultsInner() {
  const router = useRouter()
  const params = useSearchParams()
  const sessionId = params.get('session')
  const link = params.get('link')
  const readOnly = Boolean(link)
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [status, setStatus] = useState(null)
  const [config, setConfig] = useState({ emailLink: false })
  const [open, setOpen] = useState(null)
  const [regenerating, setRegenerating] = useState(null)
  const viewed = useRef(false)

  const load = useCallback(async () => {
    const url = link ? `/api/photos?link=${encodeURIComponent(link)}` : `/api/photos?sessionId=${encodeURIComponent(sessionId || '')}`
    const r = await (link ? fetch(url) : apiFetch(url))
    const d = await r.json().catch(() => ({}))
    if (!r.ok) { setError(d.error || 'We could not open these photos.'); return null }
    const safe = { ...d, photos: Array.isArray(d.photos) ? d.photos : [] }
    setData(safe)
    return safe
  }, [link, sessionId])

  useEffect(() => {
    if (!sessionId && !link) { router.replace('/'); return }
    load()
    if (!readOnly) {
      getPurchaseStatus(sessionId).then(setStatus).catch(() => {})
      fetch('/api/config').then((r) => r.json()).then(setConfig).catch(() => {})
    }
  }, [link, load, readOnly, router, sessionId])

  // A paid pack keeps arriving: refresh until the session is complete.
  useEffect(() => {
    if (!data?.paid) return
    const filling = data.status === 'running' || data.status === 'pending' || (data.target && data.photos.length < data.target && data.status !== 'complete' && data.status !== 'need_selfies')
    if (!filling) return
    const t = setTimeout(load, 4000)
    return () => clearTimeout(t)
  }, [data, load])

  useEffect(() => {
    if (data && !viewed.current) { viewed.current = true; trackClientEvent(EVENTS.RESULTS_VIEW, { sessionId, paid: data.paid, count: data.photos.length }) }
  }, [data, sessionId])

  const photos = data?.photos || []
  const revealed = photos.filter((p) => !p.locked)
  const locked = photos.filter((p) => p.locked)
  const pack = PACKS[data?.pack] || null
  const canRegen = Boolean(status && ((status.pack === 'vip' && status.regenUntil && new Date(status.regenUntil) > new Date()) || status.credits > 0))

  const regen = useCallback(async (photo) => {
    setOpen(null)
    setRegenerating(photo.id)
    trackClientEvent(EVENTS.REVISION_USED, { photoId: photo.id })
    const r = await apiFetch('/api/generate', { method: 'POST', body: JSON.stringify({ sessionId, mode: 'regen', photoId: photo.id }) })
    const d = await r.json().catch(() => ({}))
    setRegenerating(null)
    if (d.code === 'NEED_SELFIES') { toast(d.error, { duration: 6000 }); router.push(`/onboard?resume=${sessionId}`); return }
    if (!r.ok) { toast.error(d.error || 'That take did not work. Nothing was charged.'); return }
    toast.success('New take added')
    await load()
    getPurchaseStatus(sessionId).then(setStatus).catch(() => {})
  }, [load, router, sessionId])

  if (error) {
    return (
      <main className="mx-auto flex min-h-[100dvh] max-w-[560px] flex-col justify-center px-5">
        <h1 className="serif text-[38px] leading-tight">{error}</h1>
        <p className="mt-3 text-[15px] text-muted">Photos are kept for 24 hours on a free preview and 30 days with a pack.</p>
        <button onClick={() => router.push('/')} className="btn-primary mt-8 w-full">Back to ProfileMuse</button>
      </main>
    )
  }
  if (!data) {
    return (
      <main className="mx-auto min-h-[100dvh] max-w-[560px] px-5">
        <div className="flex h-14 items-center"><Wordmark /></div>
        <div className="mt-6 aspect-[4/5] w-full animate-pulse rounded-3xl bg-surface" />
      </main>
    )
  }

  // ---------- Free preview: 1 clean (watermarked) + the rest locked ----------
  if (!data.paid) {
    const hero = revealed[0]
    const n = locked.length
    return (
      <main className="mx-auto min-h-[100dvh] max-w-[560px] px-5 pb-36">
        <div className="flex h-14 items-center"><Wordmark /></div>
        <p className="eyebrow mt-2">Your free preview</p>
        <h1 className="serif mt-2 text-[40px] leading-[1.02]">Here's you, on a good day.</h1>

        {hero ? (
          <div className="mt-6">
            <PhotoCard photo={hero} index={0} onOpen={() => setOpen(hero)} className="rounded-3xl" />
            <p className="mt-2 text-[13px] text-muted">{vibeLabel(hero.vibe)} · preview with a small watermark, removed in any pack</p>
          </div>
        ) : (
          <p className="card mt-6 p-5 text-[15px] text-muted">Your preview is still developing. Check back in a minute.</p>
        )}

        {n > 0 && (
          <section className="mt-8">
            <h2 className="eyebrow">{n} more {n === 1 ? 'is' : 'are'} ready</h2>
            <div className="mt-3 grid grid-cols-3 gap-2" data-testid="locked-grid">
              {locked.map((p, i) => <PhotoCard key={p.id} photo={p} index={i + 1} />)}
            </div>
          </section>
        )}

        {!readOnly && config.emailLink && <EmailCard sessionId={sessionId} expiresAt={data.expiresAt} />}

        <p className="mt-8 text-[13px] leading-relaxed text-faint">
          AI-generated from your selfies. Your selfies are deleted within 24 hours of upload; this preview stays here until {when(data.expiresAt)}.
        </p>

        <div className="fixed inset-x-0 bottom-0 z-40 px-3 pb-safe pt-3" data-testid="unlock-bar">
          <div className="glass mx-auto flex max-w-[560px] items-center gap-3 rounded-[22px] p-2.5 pl-4 shadow-[0_-12px_40px_rgba(0,0,0,0.45)]">
            <span className="text-champagne"><LockGlyph size={20} /></span>
            <p className="min-w-0 flex-1 text-[14px] leading-snug">
              {n > 0 ? <>{n} more photo{n === 1 ? '' : 's'} of you {n === 1 ? 'is' : 'are'} ready</> : <>Get the full shoot in HD</>}
            </p>
            {readOnly ? (
              <span className="shrink-0 px-2 text-[13px] text-muted">Unlock in the app</span>
            ) : (
              <button onClick={() => { trackClientEvent(EVENTS.UNLOCK_BAR_CLICK, { sessionId, locked: n }); router.push(`/upgrade?session=${sessionId}`) }}
                className="btn-primary shrink-0 px-4 text-[15px]" style={{ minHeight: 48 }} data-testid="unlock-cta">
                Unlock HD Pack
              </button>
            )}
          </div>
        </div>

        <AnimatePresence>{open && <Viewer photo={open} index={0} onClose={() => setOpen(null)} canRegen={false} onRegen={() => {}} sessionId={sessionId} readOnly={readOnly} />}</AnimatePresence>
      </main>
    )
  }

  // ---------- Paid ----------
  const filling = data.status === 'running' || (data.target && photos.length < data.target && data.status !== 'complete' && data.status !== 'need_selfies')
  const needSelfies = data.status === 'need_selfies'
  return (
    <main className="mx-auto min-h-[100dvh] max-w-[560px] px-5 pb-16">
      <div className="flex h-14 items-center justify-between"><Wordmark />{pack && <span className="text-[13px] text-champagne">{pack.name}</span>}</div>
      <p className="eyebrow mt-2">Your shoot</p>
      <div className="mt-2 flex items-baseline justify-between gap-3">
        <h1 className="serif text-[40px] leading-[1.02]">Your photos.</h1>
        <span className="text-sm tabular-nums text-muted" data-testid="paid-count">{photos.length}{data.target ? ` of ${data.target}` : ''}</span>
      </div>
      {filling && (
        <div className="mt-4">
          <div className="h-[3px] overflow-hidden rounded-full bg-white/10"><div className="h-full bg-champagne transition-[width] duration-700" style={{ width: `${Math.round((photos.length / Math.max(1, data.target)) * 100)}%` }} /></div>
          <p className="mt-2 text-[13px] text-muted">Still developing. New photos appear here by themselves.</p>
        </div>
      )}
      {needSelfies && !readOnly && (
        <div className="card mt-5 p-5">
          <p className="text-[15px]">Your selfies were deleted after 24 hours, as promised. Add 4 new ones to finish your pack. Nothing you paid for is lost.</p>
          <button onClick={() => router.push(`/onboard?resume=${sessionId}`)} className="btn-primary mt-4 w-full">Add selfies</button>
        </div>
      )}

      <div className="mt-6 grid grid-cols-2 gap-2.5" data-testid="paid-grid">
        {photos.map((p, i) => (
          <PhotoCard key={p.id} photo={p} index={i} onOpen={() => setOpen(p)} label={vibeLabel(p.vibe)} busy={regenerating === p.id} />
        ))}
      </div>

      {!readOnly && pack?.bios && <ProfileKit sessionId={sessionId} photos={photos} />}

      {!readOnly && status?.addonEligible && (
        <button onClick={() => router.push(`/upsell?session=${sessionId}`)} className="card mt-10 flex w-full items-center gap-4 p-4 text-left">
          <img src="/vibes/beach.webp" alt="" className="h-16 w-14 shrink-0 rounded-lg object-cover" />
          <span className="flex-1">
            <span className="block text-[15px]">{ADDONS.travel15.name}</span>
            <span className="block text-[13px] text-muted">One-time {ADDONS.travel15.listPrice}. From the same selfies.</span>
          </span>
        </button>
      )}
      {!readOnly && pack && pack.id !== 'vip' && (
        <button onClick={() => router.push(`/upgrade?session=${sessionId}`)} className="mt-3 min-h-[48px] w-full text-sm text-muted underline underline-offset-4">Need more? See bigger packs</button>
      )}

      <p className="mt-8 text-[13px] leading-relaxed text-faint">
        AI-generated from your selfies. Save the ones you like: this shoot stays here until {when(data.expiresAt)}.
        {canRegen && pack?.id === 'vip' && status?.regenUntil ? ` Unlimited new takes until ${when(status.regenUntil)}.` : ''}
      </p>

      <AnimatePresence>
        {open && <Viewer photo={open} index={photos.indexOf(open)} onClose={() => setOpen(null)} canRegen={canRegen} onRegen={regen} sessionId={sessionId} readOnly={readOnly} />}
      </AnimatePresence>
    </main>
  )
}

export default function ResultsPage() {
  return (
    <Suspense fallback={<div className="min-h-[100dvh] bg-obsidian" />}>
      <ResultsInner />
    </Suspense>
  )
}
