'use client'
import { Suspense, useEffect, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import PackCards from '@/components/PackCards'
import { apiFetch } from '@/lib/apiFetch'
import { getPurchaseStatus } from '@/lib/playBillingClient'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'

function BackButton({ onClick }) {
  return (
    <button onClick={onClick} aria-label="Back" className="-ml-2 flex h-12 w-12 items-center justify-center rounded-full text-muted hover:text-ink">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M15 5l-7 7 7 7" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>
    </button>
  )
}

function UpgradeInner() {
  const router = useRouter()
  const sessionId = useSearchParams().get('session')
  const [photos, setPhotos] = useState([])
  const [currentPack, setCurrentPack] = useState(null)

  useEffect(() => {
    trackClientEvent(EVENTS.UPGRADE_VIEW, { sessionId })
    if (!sessionId) return
    apiFetch(`/api/photos?sessionId=${encodeURIComponent(sessionId)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setPhotos((d.photos || []).filter((p) => p.isPreview).slice(0, 4)))
      .catch(() => {})
    getPurchaseStatus(sessionId).then((s) => setCurrentPack(s.pack || null)).catch(() => {})
  }, [sessionId])

  return (
    <main className="mx-auto min-h-[100dvh] max-w-[560px] px-5">
      <div className="flex h-14 items-center"><BackButton onClick={() => router.back()} /></div>
      <p className="eyebrow">{currentPack ? 'Upgrade' : 'Unlock HD'}</p>
      <h1 className="serif mt-2 text-[38px] leading-[1.04]">{currentPack ? 'Go bigger.' : 'Keep every photo of you.'}</h1>
      <p className="mt-3 text-[15px] text-muted">Each pack is one payment. Your previews come with it, clean and in full resolution.</p>

      {photos.length > 0 && (
        <div className="mt-6 grid grid-cols-4 gap-2" role="group" aria-label="Your previews">
          {photos.map((p) => (
            <div key={p.id} className="relative aspect-[4/5] overflow-hidden rounded-xl border border-line bg-surface">
              <img src={p.url} alt="" className={`h-full w-full object-cover ${p.locked ? 'photo-locked' : ''}`} />
            </div>
          ))}
        </div>
      )}

      <div className="mt-8">
        <PackCards sessionId={sessionId} currentPack={currentPack} />
      </div>
    </main>
  )
}

export default function UpgradePage() {
  return (
    <Suspense fallback={<div className="min-h-[100dvh] bg-obsidian" />}>
      <UpgradeInner />
    </Suspense>
  )
}
