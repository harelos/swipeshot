import { cert, getApps, initializeApp } from 'firebase-admin/app'
import { getAuth } from 'firebase-admin/auth'

function firebaseApp() {
  if (getApps().length) return getApps()[0]
  const projectId = process.env.FIREBASE_PROJECT_ID
  const clientEmail = process.env.FIREBASE_CLIENT_EMAIL
  const privateKey = process.env.FIREBASE_PRIVATE_KEY?.replace(/\\n/g, '\n')
  if (!projectId || !clientEmail || !privateKey) throw new Error('Firebase Admin credentials are not configured')
  return initializeApp({ credential: cert({ projectId, clientEmail, privateKey }) })
}

export async function verifyFirebaseIdToken(token) {
  if (!token || typeof token !== 'string') return null
  try {
    const decoded = await getAuth(firebaseApp()).verifyIdToken(token, true)
    return {
      id: decoded.uid,
      uid: decoded.uid,
      email: decoded.email?.toLowerCase() || null,
      emailVerified: Boolean(decoded.email_verified),
      // Administrative access is an explicit Firebase custom claim. It is
      // intentionally never inferred from an email address or a client value.
      admin: decoded.admin === true,
    }
  } catch {
    return null
  }
}
