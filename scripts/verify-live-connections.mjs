import pg from 'pg'
import { cert, getApps, initializeApp } from 'firebase-admin/app'
import { getAuth } from 'firebase-admin/auth'

function required(name) {
  const value = process.env[name]
  if (!value) throw new Error(`Missing required configuration: ${name}`)
  return value
}

async function verifyPostgres() {
  const pool = new pg.Pool({
    connectionString: required('DATABASE_URL'),
    ssl: { rejectUnauthorized: false },
    connectionTimeoutMillis: 10_000,
  })
  try {
    await pool.query('SELECT 1')
    console.log('RAILWAY_POSTGRES_SELECT_1=OK')
  } finally {
    await pool.end()
  }
}

async function verifyFirebase() {
  if (!getApps().length) {
    initializeApp({
      credential: cert({
        projectId: required('FIREBASE_PROJECT_ID'),
        clientEmail: required('FIREBASE_CLIENT_EMAIL'),
        privateKey: required('FIREBASE_PRIVATE_KEY').replace(/\\n/g, '\n'),
      }),
    })
  }
  await getAuth().listUsers(1)
  console.log('FIREBASE_ADMIN_READONLY=OK')
}

let failed = false

try {
  await verifyPostgres()
} catch (error) {
  failed = true
  console.log(`RAILWAY_POSTGRES_SELECT_1=FAILED:${error.code || error.name}`)
}

try {
  await verifyFirebase()
} catch (error) {
  failed = true
  console.log(`FIREBASE_ADMIN_READONLY=FAILED:${error.code || error.name}`)
}

if (failed) process.exitCode = 2
