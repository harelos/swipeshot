/**
 * Analytics Event Tracking
 *
 * Lightweight funnel analytics stored in Railway Postgres.
 * Tracks user journey: landing → upload → chat → generate → results → upgrade → payment.
 *
 * This data answers the two questions every investor/acquirer asks:
 * 1. "What's your funnel conversion rate?"
 * 2. "Show me cohort retention."
 */

import { railwayAdmin } from './railwayClient'

/**
 * Track an analytics event.
 *
 * @param {string} event - Event name (see EVENT_* constants below)
 * @param {object} props - Event properties
 * @param {string} props.userId - anon ID or real user ID
 * @param {string} [props.sessionId] - generation session ID (if applicable)
 * @param {object} [props.meta] - arbitrary metadata (JSON)
 * @param {Request} [props.request] - HTTP request (for IP/UA extraction)
 */
export async function trackEvent(event, props = {}) {
  try {
    const sb = railwayAdmin()

    const ip = props.request
      ? (props.request.headers?.get('x-forwarded-for')?.split(',')[0]?.trim()
        || props.request.headers?.get('x-real-ip')
        || null)
      : null

    const userAgent = props.request
      ? props.request.headers?.get('user-agent') || null
      : null

    await sb.from('analytics_events').insert({
      event,
      user_id: props.userId || null,
      session_id: props.sessionId || null,
      ip_address: ip,
      user_agent: userAgent,
      meta: props.meta || null,
    })
  } catch (err) {
    // Non-critical — never break the app for analytics
    console.warn('[Analytics] Failed to track event:', event, err.message)
  }
}

/**
 * Client-side event tracking (calls /api/analytics endpoint).
 * Use this in React components.
 */
export async function trackClientEvent(event, meta = {}) {
  try {
    // Use navigator.sendBeacon for fire-and-forget (won't block navigation)
    const payload = JSON.stringify({ event, meta })
    if (navigator.sendBeacon) {
      navigator.sendBeacon('/api/analytics', payload)
    } else {
      fetch('/api/analytics', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: payload,
        keepalive: true,
      }).catch(() => {})
    }
  } catch {
    // Silent fail — analytics should never affect UX
  }
}

// ─── Event name constants ──────────────────────────────────────────────────────

// Funnel events (in order)
export const EVENTS = {
  // Landing page
  LANDING_VIEW:       'landing.view',
  LANDING_CTA_CLICK:  'landing.cta_click',

  // Upload step
  UPLOAD_START:       'upload.start',
  UPLOAD_PHOTO_ADDED: 'upload.photo_added',
  UPLOAD_COMPLETE:    'upload.complete',

  // Chat step
  CHAT_START:         'chat.start',
  CHAT_COMPLETE:      'chat.complete',

  // Preview / Generation
  PREVIEW_VIEW:       'preview.view',
  GENERATE_START:     'generate.start',
  GENERATE_COMPLETE:  'generate.complete',
  GENERATE_FAIL:      'generate.fail',

  // Results
  RESULTS_VIEW:       'results.view',
  PHOTO_DOWNLOAD:     'photo.download',

  // Monetization
  UPGRADE_VIEW:       'upgrade.view',
  UPGRADE_CLICK:      'upgrade.click',
  PAYMENT_START:      'payment.start',
  PAYMENT_COMPLETE:   'payment.complete',

  // Revisions
  REVISION_USED:      'revision.used',

  // Cancel flow
  CANCEL_REASON:      'cancel.reason',
  CANCEL_CONFIRMED:   'cancel.confirmed',
  CANCEL_DOWNGRADED:  'cancel.downgraded',
  CANCEL_PAUSED:      'cancel.paused',

  // Device / rate limit hits
  DEVICE_LIMITED:     'device.limited',
  RATE_LIMITED:       'rate.limited',
}
