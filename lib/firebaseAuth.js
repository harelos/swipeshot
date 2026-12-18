import { cert, getApps, initializeApp } from 'firebase-admin/app'
import { getAuth } from 'firebase-admin/auth'

export class AuthUnavailableError extends Error {
  constructor(message = 'Firebase Admin credentials are not configured') { super(message); this.name = 'AuthUnavailableError' }
}

function firebaseApp() {
  if (getApps().length) return getApps()[0]
  const projectId = process.env.FIREBASE_PROJECT_ID
  const clientEmail = process.env.FIREBASE_CLIENT_EMAIL
  const privateKey = process.env.FIREBASE_PRIVATE_KEY?.replace(/\\n/g, '\n')
  if (!projectId || !clientEmail || !privateKey) throw new AuthUnavailableError()
  return initializeApp({ credential: cert({ projectId, clientEmail, privateKey }) })
}

/**
 * Verifies a Firebase ID token (anonymous or signed-in). Returns null for an
 * invalid, expired or revoked token. Throws AuthUnavailableError when the
 * server itself cannot verify (missing credentials), so callers fail closed
 * with 503 instead of treating the request as anonymous.
 */
export async function verifyFirebaseIdToken(token) {
  if (!token || typeof token !== 'string') return null
  const auth = getAuth(firebaseApp())
  try {
    const decoded = await auth.verifyIdToken(token, true)
    return {
      id: decoded.uid,
      uid: decoded.uid,
      email: decoded.email?.toLowerCase() || null,
      emailVerified: Boolean(decoded.email_verified),
      isAnonymous: decoded.firebase?.sign_in_provider === 'anonymous',
      // Administrative access is an explicit Firebase custom claim. It is
      // intentionally never inferred from an email address or a client value.
      admin: decoded.admin === true,
    }
  } catch (error) {
    if (error?.code === 'app/invalid-credential') throw new AuthUnavailableError(error.message)
    return null
  }
}
