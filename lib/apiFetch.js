/**
 * Authenticated fetch wrapper
 * Automatically adds the x-profilemuse-key header to every API call.
 * Use this instead of raw fetch() for all /api/* calls.
 */
export async function apiFetch(url, options = {}) {
  const headers = {
    'Content-Type': 'application/json',
    'x-profilemuse-key': process.env.NEXT_PUBLIC_API_SECRET || '',
    ...(options.headers || {}),
  }

  // Firebase is optional for anonymous onboarding. When a user is signed in,
  // send a freshly verified bearer token; the Railway server remains the
  // authority for profile, entitlement, and session ownership.
  if (typeof window !== 'undefined' && process.env.NEXT_PUBLIC_FIREBASE_API_KEY) {
    try {
      const { firebaseClientAuth } = await import('./firebaseClient')
      const token = await firebaseClientAuth().currentUser?.getIdToken()
      if (token) headers.Authorization = `Bearer ${token}`
    } catch {
      // Anonymous flows intentionally continue without a Firebase token.
    }
  }

  return fetch(url, { ...options, headers })
}
