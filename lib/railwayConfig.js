const required = ['DATABASE_URL', 'PRIVATE_IMAGE_STORAGE_PATH', 'SESSION_OWNERSHIP_SECRET', 'PRIVATE_STORAGE_SIGNING_SECRET']

export function railwayConfig() {
  const missing = required.filter((name) => !process.env[name])
  if (missing.length) throw new Error(`Railway backend is not configured: ${missing.join(', ')}`)
  return {
    databaseUrl: process.env.DATABASE_URL,
    storagePath: process.env.PRIVATE_IMAGE_STORAGE_PATH,
    appUrl: process.env.NEXT_PUBLIC_APP_URL,
    privateAssetSecret: process.env.PRIVATE_STORAGE_SIGNING_SECRET,
  }
}

export function railwayReadiness() {
  const missing = required.filter((name) => !process.env[name])
  return { ready: missing.length === 0, missing }
}
