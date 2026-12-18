import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { google } from 'googleapis'
import { cert, getApps, initializeApp } from 'firebase-admin/app'
import { getAuth } from 'firebase-admin/auth'

const require = createRequire(import.meta.url)
const vault = require('C:/Users/Lenovo/Desktop/mission-control-sandbox/foundry-vault.js')
let raw = vault.getSecret('env.FIREBASE_SERVICE_ACCOUNT_JSON', 'root')
let serviceAccount
try {
  serviceAccount = JSON.parse(raw)
} catch {
  const foundryData = JSON.parse(await readFile('C:/Users/Lenovo/Desktop/mission-control-sandbox/data.json', 'utf8'))
  raw = foundryData?.settings?.firebase?.serviceAccountJson
  serviceAccount = JSON.parse(raw)
  vault.setSecret({
    name: 'env.FIREBASE_SERVICE_ACCOUNT_JSON',
    value: raw,
    kind: 'service-account-json',
    provider: 'firebase',
    env: 'FIREBASE_SERVICE_ACCOUNT_JSON',
    description: 'Firebase Admin service account repaired from the owner-managed Foundry connection',
  })
}
if (!serviceAccount.project_id || !serviceAccount.client_email || !serviceAccount.private_key) {
  throw new Error('Foundry Firebase service-account entry is incomplete')
}

const auth = new google.auth.GoogleAuth({
  credentials: serviceAccount,
  scopes: ['https://www.googleapis.com/auth/cloud-platform'],
})
const serviceusage = google.serviceusage({ version: 'v1', auth })
const apiName = `projects/${serviceAccount.project_id}/services/identitytoolkit.googleapis.com`

if (!getApps().length) initializeApp({ credential: cert(serviceAccount) })
let firebaseVerified = false
let apiState = 'UNKNOWN'
try {
  await getAuth().listUsers(1)
  firebaseVerified = true
  apiState = 'ENABLED'
} catch (error) {
  try {
    await serviceusage.services.enable({ name: apiName })
    apiState = 'ENABLE_REQUESTED'
  } catch (enableError) {
    apiState = `ENABLE_FAILED:${enableError.code || enableError.name}`
  }
  if (!firebaseVerified) process.exitCode = 2
}

console.log(`FIREBASE_VAULT_PROJECT_ID=${serviceAccount.project_id}`)
console.log(`FIREBASE_AUTH_API_STATE=${apiState}`)
console.log(`FIREBASE_ADMIN_READONLY=${firebaseVerified ? 'OK' : 'FAILED'}`)
