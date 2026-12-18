'use client'
import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import { Check, RotateCcw, ShieldCheck, Zap } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { buyPlayProduct, getPlayCatalog, isNativePlayBilling, onPlayPurchase, restorePlayPurchases, verifyPlayPurchase } from '@/lib/playBillingClient'
import { trackClientEvent, EVENTS } from '@/lib/analyticsClient'
import toast from 'react-hot-toast'

const PLAN_COPY = {
  starter: { label: 'Starter', features: ['10 Shots per month', 'No watermark', 'Instant download'] },
  pro: { label: 'Pro', features: ['50 Shots per month', 'HD quality photos', 'AI-written dating bios', 'Photo revisions'] },
  personal: { label: 'Personal', features: ['Priority rendering', '4K+ quality', 'AI bios + custom rewrites'] },
}

export default function PricingCards({ sessionId }) {
  const { user, setTier, setIsPremium } = useSessionStore()
  const [catalog, setCatalog] = useState([])
  const [loading, setLoading] = useState(null)

  const plans = useMemo(() => catalog.map((product) => ({ ...product, ...PLAN_COPY[product.tier] })), [catalog])

  async function confirmPurchase(purchase) {
    const product = catalog.find((item) => item.id === purchase.productId && item.type === purchase.productType)
    if (!product || !purchase.purchaseToken) return
    const entitlement = await verifyPlayPurchase({ sessionId, productId: product.id, productType: product.type, purchaseToken: purchase.purchaseToken })
    setTier(entitlement.tier)
    setIsPremium(entitlement.isPaid)
    toast.success(entitlement.isPaid ? 'Purchase verified. Your plan is active.' : 'Purchase is pending or no longer active.')
  }

  useEffect(() => {
    let active = true
    let listener
    if (!isNativePlayBilling()) return undefined

    getPlayCatalog().then((data) => {
      if (active) setCatalog(data.products)
    }).catch((error) => {
      if (active) toast.error(error.message)
    })
    Promise.resolve(onPlayPurchase(async (purchase) => {
      try { await confirmPurchase(purchase) } catch (error) { toast.error(error.message) }
    })).then((handle) => { listener = handle })
    return () => { active = false; listener?.remove?.() }
  }, [sessionId])

  async function selectPlan(product) {
    if (!isNativePlayBilling()) {
      toast.error('Purchases are available in the ProfileMuse Android app.')
      return
    }
    if (!user?.email) {
      toast.error('Add your email on the results screen before purchasing.')
      return
    }
    setLoading(product.id)
    try {
      trackClientEvent(EVENTS.UPGRADE_CLICK, { plan: product.tier })
      const purchase = await buyPlayProduct(product)
      await confirmPurchase(purchase)
      trackClientEvent(EVENTS.PAYMENT_START, { plan: product.tier })
    } catch (error) {
      toast.error(error.message || 'Unable to open Google Play.')
    } finally {
      setLoading(null)
    }
  }

  async function restore() {
    setLoading('restore')
    try {
      const restored = await restorePlayPurchases()
      for (const purchase of restored.purchases || []) await confirmPurchase(purchase)
      if (!restored.purchases?.length) toast('No previous Google Play purchases were found.')
    } catch (error) {
      toast.error(error.message || 'Unable to restore purchases.')
    } finally {
      setLoading(null)
    }
  }

  if (!isNativePlayBilling()) {
    return <div className="rounded-2xl border border-border bg-surface p-5 text-center"><ShieldCheck className="mx-auto mb-3 text-accent" /><h2 className="font-semibold">Google Play purchase</h2><p className="mt-2 text-sm text-muted">Plans can be purchased and restored in the ProfileMuse Android app. Your free results remain available here.</p></div>
  }

  return <div className="space-y-4">
    {plans.map((plan) => <motion.div key={plan.id} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="rounded-2xl border border-border bg-surface p-5">
      <h3 className="text-lg font-semibold">{plan.label}</h3>
      <ul className="my-4 space-y-2">{plan.features.map((feature) => <li key={feature} className="flex gap-2 text-sm text-muted"><Check size={14} className="mt-0.5 text-accent" />{feature}</li>)}</ul>
      <button onClick={() => selectPlan(plan)} disabled={Boolean(loading)} className="w-full rounded-xl bg-accent py-3 text-sm font-semibold text-white disabled:opacity-60">{loading === plan.id ? 'Opening Google Play…' : <><Zap className="mr-1 inline" size={14} />Choose {plan.label}</>}</button>
    </motion.div>)}
    <button onClick={restore} disabled={Boolean(loading)} className="flex w-full items-center justify-center gap-2 py-2 text-sm text-muted disabled:opacity-60"><RotateCcw size={14} />{loading === 'restore' ? 'Restoring…' : 'Restore Google Play purchases'}</button>
  </div>
}
