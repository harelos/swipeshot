'use client'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import { AnimatePresence, motion } from 'framer-motion'
import toast from 'react-hot-toast'
import Wordmark from '@/components/Wordmark'
import Turnstile from '@/components/Turnstile'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import { prepareSelfie } from '@/lib/photoQuality'
import { AGE_VIBES, GENDERS, ONBOARDING_VIBES } from '@/lib/vibes'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

const MIN = 4
const MAX = 6

function Progress({ step, onBack }) {
  return (
    <div className="flex h-14 items-center gap-3">
      <button onClick={onBack} aria-label="Back" className="-ml-2 flex h-12 w-12 items-center justify-center rounded-full text-muted hover:text-ink">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M15 5l-7 7 7 7" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>
      </button>
      <div className="flex flex-1 gap-1.5" aria-hidden="true">
        {[1, 2, 3].map((i) => <div key={i} className={`h-[3px] flex-1 rounded-full ${i <= step ? 'bg-champagne' : 'bg-white/10'}`} />)}
      </div>
      <span className="w-12 text-right text-xs text-muted">{step} of 3</span>
    </div>
  )
}

function StepWho({ shoot, setShoot, ageConfirmed, setAgeConfirmed }) {
  // Asked once; stays on screen (and can be unticked) until she leaves this step.
  const [askAge] = useState(() => !ageConfirmed)
  return (
    <div>
      <h1 className="serif text-[34px] leading-[1.08]">Who are we shooting?</h1>
      <div className="mt-6 grid grid-cols-3 gap-2" role="radiogroup" aria-label="Who">
        {GENDERS.map((g) => (
          <button key={g.id} role="radio" aria-checked={shoot.gender === g.id} onClick={() => setShoot({ gender: g.id })}
            className={`min-h-[64px] rounded-2xl border px-2 text-[15px] font-medium transition ${shoot.gender === g.id ? 'border-champagne bg-champagne/10 text-ink' : 'border-line bg-surface text-muted hover:text-ink'}`}>
            {g.label}
          </button>
        ))}
      </div>
      <p className="eyebrow mt-8">Age vibe</p>
      <div className="mt-3 grid grid-cols-4 gap-2" role="radiogroup" aria-label="Age vibe">
        {AGE_VIBES.map((a) => (
          <button key={a.id} role="radio" aria-checked={shoot.ageVibe === a.id} onClick={() => setShoot({ ageVibe: a.id })}
            className={`min-h-[52px] rounded-2xl border text-[15px] font-medium transition ${shoot.ageVibe === a.id ? 'border-champagne bg-champagne/10 text-ink' : 'border-line bg-surface text-muted hover:text-ink'}`}>
            {a.label}
          </button>
        ))}
      </div>
      {askAge && (
        <label className="mt-8 flex min-h-[56px] cursor-pointer items-start gap-3 rounded-2xl border border-line bg-surface p-4">
          <input type="checkbox" checked={ageConfirmed} className="mt-0.5 h-5 w-5 shrink-0 accent-[#E2B86B]" onChange={(e) => setAgeConfirmed(e.target.checked)} data-testid="age-check" />
          <span className="text-sm text-muted">I'm 18 or older and agree to the <a href="/terms" className="text-ink underline underline-offset-2">Terms</a> and <a href="/privacy" className="text-ink underline underline-offset-2">Privacy Policy</a>.</span>
        </label>
      )}
    </div>
  )
}

function StepVibes({ shoot, setShoot }) {
  const picked = shoot.vibes || []
  function toggle(id) {
    if (picked.includes(id)) return setShoot({ vibes: picked.filter((v) => v !== id) })
    if (picked.length >= 3) { toast('Three is the magic number. Unpick one first.', { id: 'three' }); return }
    setShoot({ vibes: [...picked, id] })
  }
  return (
    <div>
      <h1 className="serif text-[34px] leading-[1.08]">Pick 3 vibes</h1>
      <p className="mt-2 text-sm text-muted">{picked.length} of 3 chosen. Your free preview uses all three.</p>
      <div className="mt-5 grid grid-cols-2 gap-3">
        {ONBOARDING_VIBES.map((v) => {
          const n = picked.indexOf(v.id) + 1
          return (
            <button key={v.id} onClick={() => toggle(v.id)} aria-pressed={n > 0} data-testid={`vibe-${v.id}`}
              className={`relative aspect-[4/5] overflow-hidden rounded-2xl border text-left transition ${n ? 'border-champagne ring-1 ring-champagne' : 'border-line'}`}>
              <img src={`/vibes/${v.id}.webp`} alt="" className={`absolute inset-0 h-full w-full object-cover transition ${n ? 'scale-[1.03]' : ''}`} />
              <span className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 via-black/40 to-transparent px-3 pb-3 pt-12 text-[15px] font-medium leading-snug">{v.label}</span>
              {n > 0 && <span className="absolute right-2.5 top-2.5 flex h-8 w-8 items-center justify-center rounded-full bg-champagne text-sm font-semibold text-obsidian">{n}</span>}
            </button>
          )
        })}
      </div>
    </div>
  )
}

function StepSelfies({ photos, setPhotos, busy }) {
  const input = useRef(null)
  const [checking, setChecking] = useState(0)
  async function add(files) {
    const list = Array.from(files || []).slice(0, MAX - photos.length)
    if (!list.length) return
    setChecking(list.length)
    const next = [...photos]
    for (const file of list) {
      const r = await prepareSelfie(file, next.map((p) => p.hash))
      if (r.status === 'reject') toast.error(r.issues[0])
      else next.push(r)
    }
    setPhotos(next.slice(0, MAX))
    setChecking(0)
  }
  const good = photos.filter((p) => p.status === 'good').length
  const warn = photos.length - good
  return (
    <div>
      <h1 className="serif text-[34px] leading-[1.08]">Add 4 to 6 selfies</h1>
      <p className="mt-2 text-sm text-muted">Different days and angles work best. Just you in the frame, no sunglasses.</p>
      <div className="mt-5 grid grid-cols-3 gap-2.5" data-testid="selfie-grid">
        {Array.from({ length: MAX }).map((_, i) => {
          const p = photos[i]
          if (p) {
            return (
              <div key={i} className="relative aspect-[3/4] overflow-hidden rounded-xl border border-line bg-surface">
                <img src={p.preview} alt={`Selfie ${i + 1}`} className="h-full w-full object-cover" />
                <button onClick={() => setPhotos(photos.filter((_, j) => j !== i))} aria-label={`Remove selfie ${i + 1}`} disabled={busy}
                  className="glass absolute right-1 top-1 flex h-9 w-9 items-center justify-center rounded-full text-ink">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>
                </button>
                <span className={`absolute inset-x-1 bottom-1 rounded-lg px-2 py-1 text-center text-[13px] leading-tight ${p.status === 'good' ? 'bg-black/60 text-ok' : 'bg-black/70 text-champagne'}`}>
                  {p.status === 'good' ? 'Good' : p.issues[0]}
                </span>
              </div>
            )
          }
          const isNext = i === photos.length
          return (
            <button key={i} onClick={() => input.current?.click()} disabled={busy || !!checking || !isNext} aria-label="Add selfies"
              className={`flex aspect-[3/4] items-center justify-center rounded-xl border border-dashed text-muted transition ${isNext ? 'border-champagne/60 text-champagne' : 'border-white/10 opacity-50'}`}>
              {checking && isNext ? <span className="text-xs">Checking…</span> : <span className="text-[28px] font-light leading-none">+</span>}
            </button>
          )
        })}
      </div>
      <input ref={input} type="file" accept="image/*" multiple hidden onChange={(e) => { add(e.target.files); e.target.value = '' }} data-testid="file-input" />
      <p className="mt-4 text-sm text-muted" aria-live="polite">
        {photos.length < MIN ? `${MIN - photos.length} more to go.` : `${good} look great${warn ? `, ${warn} could be better: swap ${warn === 1 ? 'it' : 'them'} for a sharper result` : ''}.`}
      </p>
      <ul className="mt-5 grid grid-cols-3 gap-2 text-center text-[13px] text-muted">
        <li className="card px-2 py-3">Face a window</li>
        <li className="card px-2 py-3">No filters</li>
        <li className="card px-2 py-3">Only you</li>
      </ul>
      <p className="mt-4 text-xs text-faint">Your selfies are deleted within 24 hours of upload.</p>
    </div>
  )
}

export default function Onboard() {
  const router = useRouter()
  const { shoot, setShoot, ageConfirmed, setAgeConfirmed, setSessionId } = useSessionStore()
  const [step, setStep] = useState(1)
  const [photos, setPhotos] = useState([])
  const [busy, setBusy] = useState(false)
  const [resume, setResume] = useState(null)
  const turnstile = useRef(null)

  useEffect(() => {
    // ?resume=<session>: a paid shoot whose selfies were deleted after 24 h. Only step 3.
    const id = new URLSearchParams(window.location.search).get('resume')
    if (id && /^[0-9a-f-]{36}$/i.test(id)) { setResume(id); setStep(3) } else trackClientEvent(EVENTS.STEP_WHO)
  }, [])

  const canNext = useMemo(() => {
    if (step === 1) return Boolean(shoot.gender && shoot.ageVibe && ageConfirmed)
    if (step === 2) return (shoot.vibes || []).length === 3
    return photos.length >= MIN && !busy
  }, [step, shoot, ageConfirmed, photos, busy])

  function back() {
    if (resume) router.push(`/results?session=${resume}`)
    else if (step === 1) router.push('/')
    else setStep(step - 1)
  }

  async function next() {
    if (!canNext) return
    if (step < 3) {
      trackClientEvent(step === 1 ? EVENTS.STEP_VIBES : EVENTS.STEP_UPLOAD)
      setStep(step + 1)
      return
    }
    setBusy(true)
    if (resume) {
      try {
        const u = await apiFetch('/api/upload', { method: 'POST', body: JSON.stringify({ sessionId: resume, photos: photos.map((p) => ({ base64: p.base64 })) }) })
        const uData = await u.json().catch(() => ({}))
        if (!u.ok) throw new Error(uData.error || 'Upload failed')
        await apiFetch('/api/generate', { method: 'POST', body: JSON.stringify({ sessionId: resume, mode: 'pack' }) })
        router.push(`/generate?session=${resume}`)
      } catch (err) {
        toast.error(err.message || 'Something went wrong. Please try again.')
        setBusy(false)
      }
      return
    }
    try {
      const s = await apiFetch('/api/session', { method: 'POST', body: JSON.stringify({ shoot, turnstileToken: turnstile.current }) })
      const sData = await s.json().catch(() => ({}))
      if (!s.ok) throw new Error(sData.error || 'Could not start your shoot')
      setSessionId(sData.sessionId)
      const u = await apiFetch('/api/upload', { method: 'POST', body: JSON.stringify({ sessionId: sData.sessionId, photos: photos.map((p) => ({ base64: p.base64 })) }) })
      const uData = await u.json().catch(() => ({}))
      if (!u.ok) throw new Error(uData.error || 'Upload failed')
      trackClientEvent(EVENTS.UPLOAD_COMPLETE, { photoCount: uData.count })
      const g = await apiFetch('/api/generate', { method: 'POST', body: JSON.stringify({ sessionId: sData.sessionId, mode: sData.pack && sData.credits > 0 ? 'pack' : 'preview' }) })
      const gData = await g.json().catch(() => ({}))
      if (!g.ok) {
        if (gData.code === 'FREE_PREVIEW_USED' || gData.code === 'IP_LIMITED') { toast(gData.error, { duration: 5000 }); router.push(`/upgrade?session=${sData.sessionId}`); return }
        throw new Error(gData.error || 'Could not start your photos')
      }
      router.push(`/generate?session=${sData.sessionId}`)
    } catch (err) {
      toast.error(err.message || 'Something went wrong. Please try again.')
      setBusy(false)
    }
  }

  return (
    <main className="mx-auto flex min-h-[100dvh] max-w-[560px] flex-col px-5">
      <Progress step={step} onBack={back} />
      <div className="flex-1 pb-6 pt-2">
        <AnimatePresence mode="wait">
          <motion.div key={step} initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -16 }} transition={{ duration: 0.2 }}>
            {step === 1 && <StepWho shoot={shoot} setShoot={setShoot} ageConfirmed={ageConfirmed} setAgeConfirmed={setAgeConfirmed} />}
            {step === 2 && <StepVibes shoot={shoot} setShoot={setShoot} />}
            {step === 3 && <StepSelfies photos={photos} setPhotos={setPhotos} busy={busy} />}
          </motion.div>
        </AnimatePresence>
      </div>
      <div className="sticky bottom-0 -mx-5 bg-gradient-to-t from-obsidian via-obsidian to-transparent px-5 pb-safe pt-6">
        {step === 3 && !resume && <Turnstile onToken={(t) => { turnstile.current = t }} />}
        <button onClick={next} disabled={!canNext} className="btn-primary w-full" data-testid="next">
          {step < 3 ? 'Continue' : busy ? 'Starting your shoot…' : resume ? 'Finish my pack' : 'Create My Free Preview'}
        </button>
      </div>
      <div className="sr-only"><Wordmark /></div>
    </main>
  )
}
