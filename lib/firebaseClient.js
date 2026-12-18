'use client'
import { getApp, getApps, initializeApp } from 'firebase/app'
import { getAuth, signInAnonymously } from 'firebase/auth'

export function firebaseConfigured() {
  return Boolean(process.env.NEXT_PUBLIC_FIREBASE_API_KEY && process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN
    && process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID && process.env.NEXT_PUBLIC_FIREBASE_APP_ID)
}

export function firebaseClientAuth() {
  const config = {
    apiKey: process.env.NEXT_PUBLIC_FIREBASE_API_KEY,
    authDomain: process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN,
    projectId: process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID,
    appId: process.env.NEXT_PUBLIC_FIREBASE_APP_ID,
  }
  if (!firebaseConfigured()) throw new Error('Firebase web configuration is missing')
  return getAuth(getApps().length ? getApp() : initializeApp(config))
}

let pending = null
/**
 * Returns a fresh Firebase ID token. A visitor without an account gets an
 * anonymous Firebase session once (restored on later opens), which is what the
 * server verifies for the free preview.
 */
export async function currentIdToken() {
  if (!firebaseConfigured()) return null
  if (!pending) {
    pending = (async () => {
      const auth = firebaseClientAuth()
      await auth.authStateReady()
      if (!auth.currentUser) await signInAnonymously(auth)
      return auth
    })().catch((error) => { pending = null; throw error })
  }
  const auth = await pending
  return auth.currentUser ? auth.currentUser.getIdToken() : null
}
