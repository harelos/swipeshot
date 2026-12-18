'use client'
import { Suspense, useEffect, useRef, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import toast from 'react-hot-toast'
import { ADDONS } from '@/lib/packs'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import { Check, afterPurchase } from '@/components/PackCards'
import {
  buyPlayProduct, getPlayCatalog, getPlayPrices, getPurchaseStatus, isNativePlayBilling, verifyPlayPurchase,
} from '@/lib/playBillingClient'

const ADDON = ADDONS.travel15

/**
 * The one post-purchase offer. Shown once, right after a pack, and only when it
 * adds something she doesn't already have (not to Studio VIP, not twice).
 * No timer, no "only today": the price is the same tomorrow.
 */
function UpsellInner() {
  const router = useRouter()
  const sessionId = useSearchParams().get('session')
  const [ready, setReady] = useState(false)
  const [price, setPrice] = useState(ADDON.listPrice)
  const [busy, setBusy] = useState(false)
  const product = useRef(null)
  const toPhotos = () => router.replace(`/generate?session=${sessionId || ''}`)

  useEffect(() => {
    let alive = true
    ;(async () => {
      try {
        if (sessionId) {
          const status = await getPurchaseStatus(sessionId)
          if (!status.addonEligible) { toPhotos(); return }
        }
        if (isNativePlayBilling()) {
          const catalog = await getPlayCatalog()
          product.current = catalog.products.find((p) => p.sku === ADDON.id) || null
          const prices = await getPlayPrices(catalog)
          if (alive && prices[ADDON.id]) setPrice(prices[ADDON.id])
        }
      } catch { /* show the offer with the list price; buying re-checks */ }
      if (alive) { setReady(true); trackClientEvent(EVENTS.ADDON_VIEW, { sessionId }) }
    })()
    return () => { alive = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId])

  async function buy() {
    trackClientEvent(EVENTS.ADDON_CLICK, { sessionId })
    if (!product.current) { toast.error('This add-on is not available in Google Play yet.'); return }
    setBusy(true)
    try {
      const purchase = await buyPlayProduct(product.current)
      const result = await verifyPlayPurchase({ sessionId, productId: product.current.id, purchaseToken: purchase.purchaseToken })
      toast.success('15 more photos are on their way')
      await afterPurchase(router, sessionId, result)
    } catch (err) {
      if (!/cancel/i.test(String(err?.message))) toast.error('The purchase did not go through. You were not charged.')
      setBusy(false)
    }
  }

  if (!ready) return <div className="min-h-[100dvh] bg-obsidian" />

  return (
    <main className="mx-auto flex min-h-[100dvh] max-w-[560px] flex-col px-5">
      <div className="flex-1 pt-10">
        <p className="eyebrow text-ok">Your pack is unlocked</p>
        <h1 className="serif mt-3 text-[38px] leading-[1.04]">Add a travel &amp; beach set?</h1>
        <p className="mt-3 text-[15px] text-muted">{ADDON.pitch}</p>

        <div className="mt-6 grid grid-cols-2 gap-2.5">
          {ADDON.vibes.map((v) => (
            <div key={v} className="relative aspect-[4/5] overflow-hidden rounded-2xl border border-line">
              <img src={`/vibes/${v}.webp`} alt="" className="h-full w-full object-cover" />
              <span className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 to-transparent px-3 pb-3 pt-10 text-[15px] font-medium">{v === 'travel' ? 'Travel & Adventure' : 'Beach & Summer'}</span>
            </div>
          ))}
        </div>

        <ul className="mt-6 space-y-2 text-[15px]">
          <li className="flex gap-2.5"><Check className="text-champagne" />15 HD photos, made from the same selfies</li>
          <li className="flex gap-2.5"><Check className="text-champagne" />Added to your photos screen with your pack</li>
          <li className="flex gap-2.5"><Check className="text-champagne" />One payment of {price}. Same price later, from your photos screen</li>
        </ul>
      </div>

      <div className="sticky bottom-0 -mx-5 bg-gradient-to-t from-obsidian via-obsidian to-transparent px-5 pb-safe pt-6">
        <button onClick={buy} disabled={busy} className="btn-primary w-full" data-testid="addon-buy">
          {busy ? 'Opening Google Play…' : `Add 15 photos · ${price}`}
        </button>
        <button onClick={toPhotos} disabled={busy} className="mt-2 min-h-[48px] w-full text-[15px] text-muted hover:text-ink" data-testid="addon-skip">
          No thanks, show my photos
        </button>
      </div>
    </main>
  )
}

export default function UpsellPage() {
  return <Suspense fallback={<div className="min-h-[100dvh] bg-obsidian" />}><UpsellInner /></Suspense>
}
