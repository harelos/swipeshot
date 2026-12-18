/**
 * fetch() for every /api call.
 *
 * Sends the visitor's Firebase ID token (anonymous for the free preview) and a
 * coarse device hash. There is deliberately no shared API key: a value shipped
 * to the browser protects nothing.
 */
export async function apiFetch(url, options = {}) {
  const headers = {
    'Content-Type': 'application/json',
    ...(options.headers || {}),
  }

  if (typeof window !== 'undefined') {
    const [{ currentIdToken }, { deviceHash }] = await Promise.all([import('./firebaseClient'), import('./deviceHash')])
    try {
      const token = await currentIdToken()
      if (token) headers.Authorization = `Bearer ${token}`
    } catch {
      // No token: the server answers 401 and the screen shows a retry.
    }
    const hash = await deviceHash()
    if (hash) headers['X-Device-Hash'] = hash
  }

  return fetch(url, { credentials: 'same-origin', ...options, headers })
}
