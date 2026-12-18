import { spawnSync } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { readFile } from 'node:fs/promises'

const railwayCli = 'C:/nvm4w/nodejs/node_modules/@railway/cli/bin/railway.js'
const servicesResult = spawnSync(process.execPath, [railwayCli, 'service', 'list', '--json'], { encoding: 'utf8' })
if (servicesResult.status !== 0) throw new Error('Unable to inspect Railway services')
const api = JSON.parse(servicesResult.stdout).find((service) => service.name === 'swipeshot-api')
if (!api) throw new Error('ProfileMuse API service was not found')

function set(name, value) {
  const result = spawnSync(process.execPath, [railwayCli, 'variable', 'set', name, '--stdin', '--service', api.id, '--skip-deploys', '--json'], {
    input: value,
    encoding: 'utf8',
    stdio: ['pipe', 'ignore', 'pipe'],
  })
  if (result.status !== 0) throw new Error(`Unable to set ${name}`)
}

const foundry = JSON.parse(await readFile('C:/Users/Lenovo/Desktop/mission-control-sandbox/data.json', 'utf8'))
const firebase = JSON.parse(foundry.settings.firebase.serviceAccountJson)
const localEnv = Object.fromEntries((await readFile('.env.local', 'utf8'))
  .split(/\r?\n/)
  .map((line) => line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$/))
  .filter(Boolean)
  .map((match) => [match[1], match[2]]))

set('FIREBASE_PROJECT_ID', firebase.project_id)
set('FIREBASE_CLIENT_EMAIL', firebase.client_email)
set('FIREBASE_PRIVATE_KEY', firebase.private_key.replace(/\r?\n/g, '\\n'))
set('SESSION_OWNERSHIP_SECRET', randomBytes(48).toString('base64url'))
set('PRIVATE_STORAGE_SIGNING_SECRET', randomBytes(48).toString('base64url'))
for (const name of ['OPENAI_API_KEY', 'REPLICATE_API_TOKEN', 'GOOGLE_CLOUD_VISION_API_KEY', 'RUNPOD_API_KEY', 'RUNPOD_FLUX_ENDPOINT_ID']) {
  if (localEnv[name]) set(name, localEnv[name])
}
console.log('RAILWAY_SERVER_SECRETS_SYNCED=OK')
