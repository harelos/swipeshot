/**
 * Device Tracking — Anti-Abuse Layer
 *
 * Prevents free-tier abuse (rotating emails/anon IDs) and bot attacks.
 *
 * Three signals combined:
 * 1. httpOnly cookie (device ID) — persists across localStorage clears
 * 2. IP address — fallback when cookies are blocked
 * 3. Client fingerprint hash — backup signal from browser properties
 *
 * Tracked in Railway Postgres `device_limits` table.
 * Free users get 1 generation per day per device.
 * Premium users are not limited.
 */

import { randomUUID } from 'crypto'

const COOKIE_NAME = '__profilemuse_did'
const COOKIE_MAX_AGE = 365 * 24 * 60 * 60 // 1 year

/**
 * Get or create the device ID from the request cookie.
 * Returns { deviceId, isNew } — isNew means we need to set the cookie in the response.
 */
export function getDeviceId(request) {
  const cookieHeader = request.headers.get('cookie') || ''
  const match = cookieHeader.match(new RegExp(`${COOKIE_NAME}=([^;]+)`))

  if (match && match[1]) {
    return { deviceId: match[1], isNew: false }
  }

  return { deviceId: randomUUID(), isNew: true }
}

/**
 * Build the Set-Cookie header value for the device ID.
 */
export function buildDeviceCookie(deviceId) {
  return `${COOKIE_NAME}=${deviceId}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${COOKIE_MAX_AGE}`
}

/**
 * Get the client IP from the request headers.
 */
export function getClientIp(request) {
  return request.headers.get('x-forwarded-for')?.split(',')[0]?.trim()
    || request.headers.get('x-real-ip')
    || 'unknown'
}

/**
 * Check if a device has exceeded its free generation limit.
 * Uses device_id (cookie) as primary key, falls back to IP.
 *
 * Returns { allowed: boolean, reason?: string }
 */
export async function checkDeviceLimit(deviceId, ip, isPremium, dataClient) {
  // Premium users are never limited by device
  if (isPremium) return { allowed: true }

  const today = new Date().toISOString().split('T')[0]

  try {
    // Check by device ID first
    const { data: deviceRow } = await dataClient
      .from('device_limits')
      .select('free_generations_today, last_generation_date, blocked')
      .eq('device_id', deviceId)
      .maybeSingle()

    if (deviceRow) {
      if (deviceRow.blocked) {
        return { allowed: false, reason: 'Device blocked for abuse.' }
      }

      const generationsToday = deviceRow.last_generation_date === today
        ? deviceRow.free_generations_today
        : 0

      if (generationsToday >= 1) {
        return {
          allowed: false,
          reason: 'You\'ve used your free photo today. Upgrade for unlimited photos!'
        }
      }
    }

    // Also check IP — catches users who clear cookies
    const { data: ipRows } = await dataClient
      .from('device_limits')
      .select('free_generations_today, last_generation_date')
      .eq('ip_address', ip)
      .eq('last_generation_date', today)

    if (ipRows && ipRows.length > 0) {
      const totalFromIp = ipRows.reduce((sum, r) => sum + (r.free_generations_today || 0), 0)
      // Allow max 2 from same IP (e.g. shared household) but not 10
      if (totalFromIp >= 3) {
        return {
          allowed: false,
          reason: 'Daily limit reached from this network. Try again tomorrow or upgrade.'
        }
      }
    }

    return { allowed: true }
  } catch (err) {
    // If table doesn't exist yet, allow (don't break the app)
    console.warn('[DeviceTracking] Check failed, allowing:', err.message)
    return { allowed: true }
  }
}

/**
 * Record a generation for this device.
 */
export async function recordGeneration(deviceId, ip, dataClient) {
  const today = new Date().toISOString().split('T')[0]

  try {
    const { data: existing } = await dataClient
      .from('device_limits')
      .select('id, free_generations_today, last_generation_date, total_generations')
      .eq('device_id', deviceId)
      .maybeSingle()

    if (existing) {
      const isNewDay = existing.last_generation_date !== today
      await dataClient.from('device_limits')
        .update({
          free_generations_today: isNewDay ? 1 : (existing.free_generations_today || 0) + 1,
          last_generation_date: today,
          total_generations: (existing.total_generations || 0) + 1,
          ip_address: ip, // Update IP in case it changed
        })
        .eq('device_id', deviceId)
    } else {
      await dataClient.from('device_limits').insert({
        device_id: deviceId,
        ip_address: ip,
        free_generations_today: 1,
        total_generations: 1,
        last_generation_date: today,
      })
    }
  } catch (err) {
    // Non-critical — don't break generation if tracking fails
    console.warn('[DeviceTracking] Record failed:', err.message)
  }
}

/**
 * Verify Cloudflare Turnstile token server-side.
 * Returns true if valid, false if invalid/missing.
 * If TURNSTILE_SECRET_KEY is not set, always returns true (disabled).
 */
export async function verifyTurnstile(token, ip) {
  // Skip Turnstile in development (localhost)
  if (process.env.NODE_ENV === 'development') {
    return true
  }

  const secret = process.env.TURNSTILE_SECRET_KEY
  if (!secret) {
    // Turnstile not configured — skip verification
    return true
  }

  if (!token) return false

  try {
    const res = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams({
        secret,
        response: token,
        remoteip: ip,
      }),
    })
    const data = await res.json()
    return data.success === true
  } catch (err) {
    console.error('[Turnstile] Verification failed:', err.message)
    return false // Fail closed — block if verification system is down
  }
}

/**
 * Check behavioral timing — was the session created too recently?
 * Bots typically go from session → generate in <10 seconds.
 * Real users take at least 30+ seconds (upload, chat, preview).
 */
export function checkSessionTiming(sessionCreatedAt) {
  if (!sessionCreatedAt) return { ok: true }

  // Skip timing check in development
  if (process.env.NODE_ENV === 'development') return { ok: true }

  const created = new Date(sessionCreatedAt).getTime()
  const now = Date.now()
  const elapsedSeconds = (now - created) / 1000

  // If less than 5 seconds since session creation → suspect
  if (elapsedSeconds < 5) {
    return { ok: false, reason: 'Request too fast. Please try again.' }
  }

  return { ok: true }
}
