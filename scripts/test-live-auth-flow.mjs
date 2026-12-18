import { randomUUID } from 'node:crypto'
import { createRequire } from 'node:module'
import { cert, getApps, initializeApp } from 'firebase-admin/app'
import { getAuth } from 'firebase-admin/auth'
import { google } from 'googleapis'

const baseUrl = 'https://swipeshot-api-production.up.railway.app'
const uid = `smoke_${randomUUID().replaceAll('-', '')}`
const require = createRequire(import.meta.url)
const vault = require('C:/Users/Lenovo/Desktop/mission-control-sandbox/foundry-vault.js')
const serviceAccount = JSON.parse(vault.revealSecret('env.FIREBASE_SERVICE_ACCOUNT_JSON'))
if (!serviceAccount?.project_id || !serviceAccount?.client_email || !serviceAccount?.private_key) throw new Error('Live Firebase Admin configuration is incomplete')

const managementAuth = new google.auth.GoogleAuth({ credentials: serviceAccount, scopes: ['https://www.googleapis.com/auth/cloud-platform'] })
const managementClient = await managementAuth.getClient()
const webApps = (await managementClient.request({ url: `https://firebase.googleapis.com/v1beta1/projects/${serviceAccount.project_id}/webApps` })).data.apps || []
if (!webApps[0]) throw new Error('ProfileMuse Firebase Web App is unavailable')
const webConfig = (await managementClient.request({ url: `https://firebase.googleapis.com/v1beta1/${webApps[0].name}/config` })).data
if (!webConfig.apiKey) throw new Error('ProfileMuse Firebase Web API key is unavailable')

if (!getApps().length) {
  initializeApp({ credential: cert({ projectId: serviceAccount.project_id, clientEmail: serviceAccount.client_email, privateKey: serviceAccount.private_key }) })
}

const auth = getAuth()
try {
  const customToken = await auth.createCustomToken(uid)
  const tokenResponse = await fetch(`https://identitytoolkit.googleapis.com/v1/accounts:signInWithCustomToken?key=${webConfig.apiKey}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token: customToken, returnSecureToken: true }),
  })
  const tokenData = await tokenResponse.json()
  if (!tokenResponse.ok || !tokenData.idToken) throw new Error('Unable to exchange Firebase custom token')

  const created = await fetch(`${baseUrl}/api/session`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ physicalProfile: { age: 30 }, personalityProfile: { photo_goal: 'expressive_authentic' } }),
  })
  const createdData = await created.json()
  const rawCookies = typeof created.headers.getSetCookie === 'function' ? created.headers.getSetCookie().join('; ') : (created.headers.get('set-cookie') || '')
  const ownerCookie = rawCookies.match(/(__profilemuse_owner_[^=]+=[^;,\s]+)/)?.[1]
  if (!created.ok || !createdData.sessionId || !ownerCookie) throw new Error('Anonymous session ownership cookie was not issued')

  const linked = await fetch(`${baseUrl}/api/auth/link`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${tokenData.idToken}`, Cookie: ownerCookie },
    body: JSON.stringify({ sessionId: createdData.sessionId }),
  })
  const linkedData = await linked.json()
  if (!linked.ok || linkedData.firebaseUid !== uid) {
    console.log(`LIVE_AUTH_LINK_STATUS=${linked.status}`)
    console.log(`LIVE_AUTH_LINK_ERROR=${linkedData.error || 'unexpected_response'}`)
    throw new Error('Authenticated session linking failed')
  }

  const owned = await fetch(`${baseUrl}/api/photos?sessionId=${encodeURIComponent(createdData.sessionId)}`, {
    headers: { Authorization: `Bearer ${tokenData.idToken}` },
  })
  if (!owned.ok) throw new Error('Authenticated session ownership was not accepted')
  console.log('LIVE_FIREBASE_TOKEN_SESSION_LINK_OWNERSHIP=OK')
} finally {
  await auth.deleteUser(uid).catch(() => {})
}
