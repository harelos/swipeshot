'use client'
import { Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { Check } from 'lucide-react'

function UpsellInner() {
  const router = useRouter()
  const sessionId = useSearchParams().get('session')
  return <main className="min-h-screen flex items-center justify-center px-5"><section className="w-full max-w-sm rounded-2xl border border-border bg-surface p-6 text-center"><Check className="mx-auto mb-3 text-green-400" size={30} /><h1 className="text-xl font-bold">Purchase status is verified in Google Play</h1><p className="mt-2 text-sm text-muted">ProfileMuse unlocks paid features only after its server verifies the Google Play purchase.</p><button onClick={() => router.push(`/results?session=${sessionId || ''}`)} className="mt-5 w-full rounded-xl bg-accent py-3 font-semibold text-white">Back to my photos</button></section></main>
}

export default function UpsellPage() { return <Suspense fallback={<div className="min-h-screen bg-bg" />}><UpsellInner /></Suspense> }
