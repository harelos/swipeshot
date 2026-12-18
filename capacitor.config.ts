import type { CapacitorConfig } from '@capacitor/cli'

const url = process.env.NEXT_PUBLIC_APP_URL
if (!url || !/^https:\/\//.test(url) || /YOUR-APP/i.test(url)) {
  throw new Error('NEXT_PUBLIC_APP_URL must be a real HTTPS URL before Capacitor sync')
}

const config: CapacitorConfig = {
  appId: 'com.tigerbrandsglobal.profilemuse',
  appName: 'ProfileMuse',
  webDir: 'public',
  // When the server answers an error (for example Railway's "Application not
  // found" 404) or cannot be reached, Capacitor loads this file from inside
  // the APK instead of showing a raw error page.
  server: { url, cleartext: false, errorPath: 'offline.html' },
  android: { backgroundColor: '#09090B' },
}

export default config
