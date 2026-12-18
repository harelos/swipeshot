import { readFile } from 'node:fs/promises'
import { google } from 'googleapis'
import { spawnSync } from 'node:child_process'

const foundry = JSON.parse(await readFile('C:/Users/Lenovo/Desktop/mission-control-sandbox/data.json', 'utf8'))
const serviceAccount = JSON.parse(foundry.settings.firebase.serviceAccountJson)
const auth = new google.auth.GoogleAuth({ credentials: serviceAccount, scopes: ['https://www.googleapis.com/auth/cloud-platform'] })
const client = await auth.getClient()

try {
  const parent = `projects/${serviceAccount.project_id}`
  const list = await client.request({ url: `https://firebase.googleapis.com/v1beta1/${parent}/webApps` })
  let app = (list.data.apps || [])[0]
  if (!app) {
    const created = await client.request({
      url: `https://firebase.googleapis.com/v1beta1/${parent}/webApps`,
      method: 'POST',
      data: { displayName: 'ProfileMuse' },
    })
    let operation = created.data
    for (let attempt = 0; !operation.done && attempt < 15; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 2_000))
      operation = (await client.request({ url: `https://firebase.googleapis.com/v1beta1/${operation.name}` })).data
    }
    if (!operation.done || operation.error) throw new Error('Firebase Web App creation did not complete')
    app = operation.response
  }
  if (app.displayName !== 'ProfileMuse') {
    app = (await client.request({
      url: `https://firebase.googleapis.com/v1beta1/${app.name}`,
      method: 'PATCH',
      params: { updateMask: 'displayName' },
      data: { displayName: 'ProfileMuse' },
    })).data
  }
  const config = (await client.request({ url: `https://firebase.googleapis.com/v1beta1/${app.name}/config` })).data
  const railwayCli = 'C:/nvm4w/nodejs/node_modules/@railway/cli/bin/railway.js'
  const servicesResult = spawnSync(process.execPath, [railwayCli, 'service', 'list', '--json'], { encoding: 'utf8' })
  const api = JSON.parse(servicesResult.stdout).find((service) => service.name === 'swipeshot-api')
  for (const [name, value] of Object.entries({
    NEXT_PUBLIC_FIREBASE_API_KEY: config.apiKey,
    NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN: config.authDomain,
    NEXT_PUBLIC_FIREBASE_PROJECT_ID: config.projectId,
    NEXT_PUBLIC_FIREBASE_APP_ID: config.appId,
  })) {
    const result = spawnSync(process.execPath, [railwayCli, 'variable', 'set', name, '--stdin', '--service', api.id, '--skip-deploys', '--json'], { input: value, encoding: 'utf8', stdio: ['pipe', 'ignore', 'pipe'] })
    if (result.status !== 0) throw new Error(`Unable to configure ${name}`)
  }
  console.log(`FIREBASE_WEB_APP_CREATED=${Boolean(app)}`)
  console.log('FIREBASE_WEB_CONFIG_RAILWAY=OK')
} catch (error) {
  console.log(`FIREBASE_WEB_APP_LIST=FAILED:${error.code || error.name}`)
}
