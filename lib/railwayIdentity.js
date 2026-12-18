import { railwayAdmin } from './railwayClient.js'
import { verifyFirebaseIdToken } from './firebaseAuth.js'

export async function firebaseIdentityFromRequest(request) {
  const header = request.headers.get('authorization') || ''
  return header.startsWith('Bearer ') ? verifyFirebaseIdToken(header.slice(7)) : null
}

export async function profileForFirebaseUser(identity) {
  if (!identity?.uid) return null
  const db = railwayAdmin()
  const existing = await db.from('profiles').select('*').eq('firebase_uid', identity.uid).maybeSingle()
  if (existing.error) throw new Error('Profile lookup failed')
  if (existing.data) return existing.data
  const created = await db.from('profiles').insert({ firebase_uid: identity.uid, email: identity.email, tier: 'free' }).select().single()
  if (created.error) throw new Error('Profile creation failed')
  return created.data
}
