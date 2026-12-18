'use client'

export async function trackClientEvent(event, meta = {}) {
  try {
    const payload = JSON.stringify({ event, meta })
    if (navigator.sendBeacon) navigator.sendBeacon('/api/analytics', payload)
    else fetch('/api/analytics', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: payload, keepalive: true }).catch(() => {})
  } catch { /* analytics never blocks the product flow */ }
}

export const EVENTS = {
  LANDING_VIEW: 'landing.view', LANDING_CTA_CLICK: 'landing.cta_click', UPLOAD_START: 'upload.start', UPLOAD_COMPLETE: 'upload.complete',
  STEP_WHO: 'onboard.who', STEP_VIBES: 'onboard.vibes', STEP_UPLOAD: 'onboard.upload', PREVIEW_VIEW: 'preview.view', GENERATE_START: 'generate.start',
  SLIDER_DRAG: 'landing.slider_drag', UNLOCK_BAR_CLICK: 'results.unlock_bar', EMAIL_LINK_SENT: 'results.email_link', ADDON_VIEW: 'addon.view', ADDON_CLICK: 'addon.click',
  GENERATE_COMPLETE: 'generate.complete', GENERATE_FAIL: 'generate.fail', RESULTS_VIEW: 'results.view', PHOTO_DOWNLOAD: 'photo.download',
  UPGRADE_VIEW: 'upgrade.view', UPGRADE_CLICK: 'upgrade.click', PAYMENT_START: 'payment.start', PAYMENT_COMPLETE: 'payment.complete',
  REVISION_USED: 'revision.used', DEVICE_LIMITED: 'device.limited', RATE_LIMITED: 'rate.limited',
}
