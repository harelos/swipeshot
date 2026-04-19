/**
 * Authenticated fetch wrapper
 * Automatically adds the x-swipeshot-key header to every API call.
 * Use this instead of raw fetch() for all /api/* calls.
 */
export async function apiFetch(url, options = {}) {
  const headers = {
    'Content-Type': 'application/json',
    'x-swipeshot-key': process.env.NEXT_PUBLIC_API_SECRET || '',
    ...(options.headers || {}),
  }

  return fetch(url, { ...options, headers })
}
