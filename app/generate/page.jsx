'use client'
import { Suspense, useEffect, useRef, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import toast from 'react-hot-toast'
import Wordmark from '@/components/Wordmark'
import { apiFetch } from '@/lib/apiFetch'
import { useSessionStore } from '@/store/sessionStore'
import { vibeById } from '@/lib/vibes'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

const POLL_MS = 2500

/** What is really happening, in order. No invented numbers. */
function stages(vibes) {
  const names = (vibes || []).map((id) => vibeById(id)?.label).filter(Boolean)
  return [
    'Reading your selfies',
    ...names.map((n) => `Setting up ${n}`),
    'Developing the film',
    'Almost there',
  ]
}

function GenerateInner() {
  const router = useRouter()
  const sessionId = useSearchParams().get('session')
  const shoot = useSessionStore((s) => s.shoot)
  const [state, setState] = useState({ status: 'running', count: 0, target: 4 })
  const [line, setLine] = useState(0)
  const [retrying, setRetrying] = useState(false)
  const [round, setRound] = useState(0)
  const done = useRef(false)
  const lines = stages(shoot?.vibes)

  useEffect(() => {
    if (!sessionId) { router.replace('/onboard'); return }
    let alive = true
    let timer
    async function poll() {
      try {
        const r = await apiFetch(`/api/generate?sessionId=${encodeURIComponent(sessionId)}`)
        const d = await r.json().catch(() => ({}))
        if (!alive) return
        if (r.ok) {
          setState(d)
          if (!done.current && (d.status === 'complete' || (d.target && d.count >= d.target && d.status !== 'running'))) {
            done.current = true
            trackClientEvent(EVENTS.GENERATE_COMPLETE, { sessionId, count: d.count })
            router.replace(`/results?session=${sessionId}`)
            return
          }
          if (d.status === 'need_selfies') { router.replace(`/onboard?resume=${sessionId}`); return }
          if (d.status === 'failed') { trackClientEvent(EVENTS.GENERATE_FAIL, { sessionId }); return }
        }
      } catch { /* keep polling: a dropped connection is not a failed shoot */ }
      timer = setTimeout(poll, POLL_MS)
    }
    poll()
    return () => { alive = false; clearTimeout(timer) }
  }, [router, sessionId, round])

  useEffect(() => {
    const t = setInterval(() => setLine((l) => Math.min(l + 1, lines.length - 1)), 9000)
    return () => clearInterval(t)
  }, [lines.length])

  async function retry() {
    setRetrying(true)
    const r = await apiFetch('/api/generate', { method: 'POST', body: JSON.stringify({ sessionId, mode: 'preview' }) })
    const d = await r.json().catch(() => ({}))
    if (!r.ok) { toast.error(d.error || 'Could not restart. Try again in a minute.'); setRetrying(false); return }
    done.current = false
    setState({ status: 'running', count: 0, target: 4 })
    setRetrying(false)
    setRound((n) => n + 1)
  }

  const target = Math.max(state.target || 4, 1)
  const pct = Math.min(100, Math.round(((state.count || 0) / target) * 100))
  const failed = state.status === 'failed'

  return (
    <main className="mx-auto flex min-h-[100dvh] max-w-[560px] flex-col px-5">
      <div className="flex h-14 items-center"><Wordmark /></div>
      <div className="flex flex-1 flex-col justify-center pb-16">
        {failed ? (
          <>
            <p className="eyebrow">Something went wrong</p>
            <h1 className="serif mt-3 text-[40px] leading-[1.04]">The shoot didn't develop.</h1>
            <p className="mt-3 text-[15px] text-muted">Nothing was used up: your free preview is still yours. Try again, or come back in a few minutes.</p>
            <button onClick={retry} disabled={retrying} className="btn-primary mt-8 w-full">{retrying ? 'Restarting…' : 'Try again'}</button>
          </>
        ) : (
          <>
            <p className="eyebrow">In the darkroom</p>
            <h1 className="serif mt-3 text-[44px] leading-[1.02]">Developing your photos.</h1>
            <div className="mt-10" aria-live="polite">
              <div className="flex items-baseline justify-between">
                <span className="text-[15px] text-ink">{lines[line]}</span>
                <span className="text-sm tabular-nums text-muted" data-testid="progress-count">{state.count || 0} of {target}</span>
              </div>
              <div className="mt-3 h-[3px] overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuemin={0} aria-valuemax={target} aria-valuenow={state.count || 0}>
                <div className="h-full rounded-full bg-champagne transition-[width] duration-700" style={{ width: `${Math.max(pct, 4)}%` }} />
              </div>
            </div>
            <div className="mt-8 flex gap-2" aria-hidden="true">
              {Array.from({ length: Math.min(target, 4) }).map((_, i) => (
                <div key={i} className={`aspect-[4/5] flex-1 rounded-xl border ${i < (state.count || 0) ? 'border-champagne/50 bg-champagne/10' : 'border-line bg-surface'} relative overflow-hidden`}>
                  {i >= (state.count || 0) && <div className="absolute inset-0 animate-pulse bg-white/[0.03]" />}
                </div>
              ))}
            </div>
            <p className="mt-8 text-sm text-muted">This usually takes a few minutes. You can lock your phone: the shoot keeps going, and your photos wait for you here.</p>
          </>
        )}
      </div>
    </main>
  )
}

export default function GeneratePage() {
  return (
    <Suspense fallback={<div className="min-h-[100dvh] bg-obsidian" />}>
      <GenerateInner />
    </Suspense>
  )
}
