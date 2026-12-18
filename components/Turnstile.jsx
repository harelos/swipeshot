'use client'
import { useCallback, useEffect, useRef } from 'react'

/**
 * Invisible Cloudflare Turnstile. The server requires its token to start an
 * anonymous free preview (and fails closed in production without a secret).
 * With no site key configured (local preview) it reports null.
 */
export default function Turnstile({ onToken }) {
  const box = useRef(null)
  const widget = useRef(null)
  const siteKey = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY

  const render = useCallback(() => {
    if (!siteKey || !box.current || widget.current != null || !window.turnstile) return
    widget.current = window.turnstile.render(box.current, {
      sitekey: siteKey,
      size: 'invisible',
      theme: 'dark',
      callback: (token) => onToken?.(token),
      'error-callback': () => onToken?.(null),
      'expired-callback': () => { if (widget.current != null) window.turnstile.reset(widget.current) },
    })
  }, [siteKey, onToken])

  useEffect(() => {
    if (!siteKey) { onToken?.(null); return undefined }
    if (!document.getElementById('cf-turnstile-script')) {
      const s = document.createElement('script')
      s.id = 'cf-turnstile-script'
      s.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?onload=onTurnstileLoad'
      s.async = true
      window.onTurnstileLoad = () => render()
      document.head.appendChild(s)
    } else if (window.turnstile) render()
    return () => { if (widget.current != null && window.turnstile) { try { window.turnstile.remove(widget.current) } catch {} widget.current = null } }
  }, [siteKey, render])

  if (!siteKey) return null
  return <div ref={box} />
}
