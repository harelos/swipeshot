import type { CapacitorConfig } from '@capacitor/cli'

const url = process.env.NEXT_PUBLIC_APP_URL
if (!url || !/^https:\/\//.test(url) || /YOUR-APP/i.test(url)) {
  throw new Error('NEXT_PUBLIC_APP_URL must be a real HTTPS URL before Capacitor sync')
}

const config: CapacitorConfig = {
  appId: 'com.tigerbrandsglobal.profilemuse',
  appName: 'ProfileMuse',
  webDir: 'public',
  server: { url, cleartext: false },
}

export default config
