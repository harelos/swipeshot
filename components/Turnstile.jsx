'use client'
import { useEffect, useRef, useCallback } from 'react'

/**
 * Invisible Cloudflare Turnstile widget.
 * Zero UX friction — no checkbox, no puzzle. Just works in the background.
 *
 * Set NEXT_PUBLIC_TURNSTILE_SITE_KEY in .env to enable.
 * If not set, onToken fires immediately with null (feature disabled).
 */
export default function Turnstile({ onToken }) {
  const containerRef = useRef(null)
  const widgetId = useRef(null)
  const scriptLoaded = useRef(false)

  const siteKey = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY

  const renderWidget = useCallback(() => {
    if (!siteKey || !containerRef.current || widgetId.current != null) return
    if (!window.turnstile) return

    widgetId.current = window.turnstile.render(containerRef.current, {
      sitekey: siteKey,
      callback: (token) => onToken?.(token),
      'error-callback': () => onToken?.(null),
      'expired-callback': () => {
        // Re-render on expiry
        if (widgetId.current != null) {
          window.turnstile.reset(widgetId.current)
        }
      },
      size: 'invisible',
      theme: 'dark',
    })
  }, [siteKey, onToken])

  useEffect(() => {
    if (!siteKey) {
      // Turnstile not configured — pass null token (feature disabled)
      onToken?.(null)
      return
    }

    // Load Turnstile script once
    if (!scriptLoaded.current && !document.getElementById('cf-turnstile-script')) {
      scriptLoaded.current = true
      const script = document.createElement('script')
      script.id = 'cf-turnstile-script'
      script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?onload=onTurnstileLoad'
      script.async = true

      window.onTurnstileLoad = () => renderWidget()
      document.head.appendChild(script)
    } else if (window.turnstile) {
      renderWidget()
    }

    return () => {
      if (widgetId.current != null && window.turnstile) {
        try { window.turnstile.remove(widgetId.current) } catch {}
        widgetId.current = null
      }
    }
  }, [siteKey, renderWidget])

  if (!siteKey) return null

  return <div ref={containerRef} />
}
