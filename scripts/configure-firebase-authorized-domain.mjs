import { readFile } from 'node:fs/promises'
import { google } from 'googleapis'

const foundry = JSON.parse(await readFile('C:/Users/Lenovo/Desktop/mission-control-sandbox/data.json', 'utf8'))
const serviceAccount = JSON.parse(foundry.settings.firebase.serviceAccountJson)
const auth = new google.auth.GoogleAuth({ credentials: serviceAccount, scopes: ['https://www.googleapis.com/auth/cloud-platform'] })
const client = await auth.getClient()
const url = `https://identitytoolkit.googleapis.com/admin/v2/projects/${serviceAccount.project_id}/config`
const domain = 'swipeshot-api-production.up.railway.app'

try {
  const current = (await client.request({ url })).data
  const domains = new Set(current.authorizedDomains || [])
  if (!domains.has(domain)) {
    domains.add(domain)
    await client.request({
      url: `${url}?updateMask=authorizedDomains`,
      method: 'PATCH',
      data: { authorizedDomains: [...domains] },
    })
  }
  console.log('FIREBASE_AUTHORIZED_DOMAIN=OK')
} catch (error) {
  console.log(`FIREBASE_AUTHORIZED_DOMAIN=FAILED:${error.code || error.name}`)
}
