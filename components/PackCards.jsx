'use client'
import { useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import toast from 'react-hot-toast'
import { PACKS } from '@/lib/packs'
import { apiFetch } from '@/lib/apiFetch'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import {
  buyPlayProduct, getPlayCatalog, getPlayPrices, getPurchaseStatus, isNativePlayBilling,
  onPlayPurchase, restorePlayPurchases, verifyPlayPurchase,
} from '@/lib/playBillingClient'

const ORDER = ['starter', 'refresh', 'vip']
const PLAY_URL = 'https://play.google.com/store/apps/details?id=com.tigerbrandsglobal.profilemuse'

export function Check({ className = '' }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true" className={`mt-[3px] shrink-0 ${className}`}>
      <path d="M5 12.5l4.2 4.2L19 7" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

/** After a verified purchase: start the pack, then the honest add-on offer if it adds anything. */
export async function afterPurchase(router, sessionId, result) {
  if (!sessionId) { router.push('/'); return }
  if (result?.isPaid) {
    await apiFetch('/api/generate', { method: 'POST', body: JSON.stringify({ sessionId, mode: 'pack' }) }).catch(() => {})
  }
  let eligible = false
  try { eligible = (await getPurchaseStatus(sessionId)).addonEligible } catch { /* go to photos */ }
  router.replace(eligible && result?.sku !== 'travel15' ? `/upsell?session=${sessionId}` : `/generate?session=${sessionId}`)
}

export default function PackCards({ sessionId, currentPack = null }) {
  const router = useRouter()
  const [selected, setSelected] = useState('refresh')
  const [prices, setPrices] = useState({})
  const [catalog, setCatalog] = useState(null)
  const [busy, setBusy] = useState(false)
  const [native, setNative] = useState(false)
  const handled = useRef(new Set())

  useEffect(() => {
    const isNative = isNativePlayBilling()
    setNative(isNative)
    if (!isNative) return
    let alive = true
    getPlayCatalog()
      .then(async (c) => { if (!alive) return; setCatalog(c); setPrices(await getPlayPrices(c)) })
      .catch(() => { if (alive) toast.error('Google Play is not reachable right now. Prices below are in USD.') })
    // Purchases that complete later (pending payment methods) arrive here.
    const sub = onPlayPurchase(async (purchase) => {
      if (!purchase.purchaseToken || handled.current.has(purchase.purchaseToken) || !sessionId) return
      handled.current.add(purchase.purchaseToken)
      try {
        const result = await verifyPlayPurchase({ sessionId, productId: purchase.productId, purchaseToken: purchase.purchaseToken })
        trackClientEvent(EVENTS.PAYMENT_COMPLETE, { sessionId, sku: result.sku })
        await afterPurchase(router, sessionId, result)
      } catch { /* the direct path below reports errors */ }
    })
    return () => { alive = false; Promise.resolve(sub).then((s) => s?.remove?.()) }
  }, [router, sessionId])

  const priceOf = (sku) => prices[sku] || PACKS[sku].listPrice

  async function buy() {
    const pack = PACKS[selected]
    trackClientEvent(EVENTS.UPGRADE_CLICK, { sessionId, sku: selected })
    if (!native) { window.location.href = PLAY_URL; return }
    if (!sessionId) { toast.error('Start a free preview first, then unlock it here.'); return }
    const product = catalog?.products?.find((p) => p.sku === selected)
    if (!product) { toast.error('This pack is not available in Google Play yet.'); return }
    setBusy(true)
    try {
      trackClientEvent(EVENTS.PAYMENT_START, { sessionId, sku: selected })
      const purchase = await buyPlayProduct(product)
      if (!purchase.purchaseToken) throw new Error('Purchase was not completed')
      if (handled.current.has(purchase.purchaseToken)) return
      handled.current.add(purchase.purchaseToken)
      const result = await verifyPlayPurchase({ sessionId, productId: product.id, purchaseToken: purchase.purchaseToken })
      trackClientEvent(EVENTS.PAYMENT_COMPLETE, { sessionId, sku: selected })
      toast.success(`${pack.name} unlocked`)
      await afterPurchase(router, sessionId, result)
    } catch (err) {
      const message = String(err?.message || '')
      if (!/cancel/i.test(message)) toast.error(message || 'The purchase did not go through. You were not charged.')
      setBusy(false)
    }
  }

  async function restore() {
    if (!native) { toast('Restore works in the Android app.'); return }
    if (!sessionId) { toast.error('Open your photos first, then restore.'); return }
    setBusy(true)
    try {
      const { purchases } = await restorePlayPurchases()
      let last = null
      for (const p of purchases) {
        if (!p.purchaseToken) continue
        try { last = await verifyPlayPurchase({ sessionId, productId: p.productId, purchaseToken: p.purchaseToken }) } catch { /* next */ }
      }
      if (last?.isPaid) { toast.success('Purchase restored'); await afterPurchase(router, sessionId, last); return }
      toast('No unused purchase to restore on this Google account.')
    } catch {
      toast.error('Could not reach Google Play. Try again.')
    }
    setBusy(false)
  }

  const visible = ORDER.filter((id) => !currentPack || PACKS[id].rank > (PACKS[currentPack]?.rank || 0))
  const choice = visible.includes(selected) ? selected : visible[0]
  if (!visible.length) {
    return <p className="card p-5 text-[15px] text-muted">You already have Studio VIP, the biggest pack.</p>
  }

  return (
    <div>
      <div className="space-y-3" role="radiogroup" aria-label="Choose a pack">
        {visible.map((id) => {
          const pack = PACKS[id]
          const on = choice === id
          return (
            <button key={id} role="radio" aria-checked={on} onClick={() => setSelected(id)} data-testid={`pack-${id}`}
              className={`relative block w-full rounded-[22px] border p-5 text-left transition ${on ? 'border-champagne bg-champagne/[0.06]' : 'border-line bg-surface'}`}>
              {pack.popular && (
                <span className="absolute -top-3 left-5 rounded-full bg-champagne px-3 py-1 text-[13px] font-semibold leading-none text-obsidian">Most Popular</span>
              )}
              <div className="flex items-baseline justify-between gap-3">
                <h3 className="serif text-[26px] leading-tight">{pack.name}</h3>
                <span className="shrink-0 text-right">
                  <span className="block text-[22px] font-semibold tabular-nums">{priceOf(id)}</span>
                  <span className="block text-[13px] text-muted">one-time</span>
                </span>
              </div>
              <ul className="mt-3 space-y-1.5">
                {pack.features.map((f) => (
                  <li key={f} className="flex gap-2.5 text-[15px] leading-snug text-ink/90"><Check className="text-champagne" />{f}</li>
                ))}
              </ul>
            </button>
          )
        })}
      </div>

      <p className="mt-5 text-center text-sm text-muted">One payment through Google Play. No subscription, nothing renews.</p>
      <button onClick={restore} disabled={busy} className="mx-auto mt-2 block min-h-[48px] px-4 text-sm text-muted underline underline-offset-4 hover:text-ink">Restore a purchase</button>

      <div className="sticky bottom-0 -mx-5 mt-4 bg-gradient-to-t from-obsidian via-obsidian to-transparent px-5 pb-safe pt-6">
        <button onClick={buy} disabled={busy || !choice} className="btn-primary w-full" data-testid="buy">
          {busy ? 'Opening Google Play…' : native ? `Unlock ${PACKS[choice]?.name} · ${priceOf(choice)}` : 'Continue in the Android app'}
        </button>
      </div>
    </div>
  )
}
