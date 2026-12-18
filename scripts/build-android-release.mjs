import { existsSync, mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { randomBytes } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import { createRequire } from 'node:module'

const root = resolve(import.meta.dirname, '..')
const android = resolve(root, 'android')
const vaultDir = resolve(process.env.USERPROFILE || process.env.HOME || root, '.foundry-vault')
const keyPath = resolve(vaultDir, 'profilemuse-upload-key.jks')
const keyAlias = 'profilemuse-upload'
const require = createRequire(import.meta.url)
const vault = require('C:/Users/Lenovo/Desktop/mission-control-sandbox/foundry-vault.js')

let password = vault.getSecret('profilemuse.upload-key-password', 'root')
if (!password) {
  password = randomBytes(32).toString('base64url')
  vault.setSecret({
    name: 'profilemuse.upload-key-password', value: password, kind: 'android-upload-key-password', provider: 'google-play',
    description: 'Password for the ProfileMuse upload key. The JKS is stored beside the DPAPI-encrypted Foundry vault.',
  })
}

mkdirSync(vaultDir, { recursive: true })
// Capacitor 8 and the native billing bridge compile with Java 21. Use the
// Android Studio JBR rather than inheriting a machine-wide Java 17 setting.
const javaHome = 'C:/Program Files/Android/Android Studio/jbr'
const keytool = resolve(javaHome, 'bin', process.platform === 'win32' ? 'keytool.exe' : 'keytool')
if (!existsSync(keytool)) throw new Error('JDK keytool was not found; set JAVA_HOME to Android Studio JBR.')

const run = (command, args, options = {}) => {
  const result = spawnSync(command, args, { cwd: android, stdio: 'inherit', ...options })
  if (result.error) throw result.error
  if (result.status !== 0) process.exit(result.status || 1)
}

if (!existsSync(keyPath)) {
  run(keytool, ['-genkeypair', '-keystore', keyPath, '-storetype', 'JKS', '-storepass', password, '-keypass', password,
    '-alias', keyAlias, '-keyalg', 'RSA', '-keysize', '4096', '-validity', '10000', '-dname', 'CN=ProfileMuse, OU=Mobile, O=TigerBrandsGlobal, L=Asuncion, ST=Central, C=PY'])
}

const releaseEnv = {
  ...process.env,
  JAVA_HOME: javaHome,
  PATH: `${resolve(javaHome, 'bin')}${process.platform === 'win32' ? ';' : ':'}${process.env.PATH}`,
  PROFILEMUSE_RELEASE_STORE_FILE: keyPath,
  PROFILEMUSE_RELEASE_STORE_PASSWORD: password,
  PROFILEMUSE_RELEASE_KEY_ALIAS: keyAlias,
  PROFILEMUSE_RELEASE_KEY_PASSWORD: password,
}
if (process.platform === 'win32') {
  run('cmd.exe', ['/d', '/s', '/c', 'call gradlew.bat bundleRelease'], { env: releaseEnv })
} else {
  run(resolve(android, 'gradlew'), ['bundleRelease'], { env: releaseEnv })
}
console.log('PROFILEMUSE_SIGNED_AAB_READY=android/app/build/outputs/bundle/release/app-release.aab')
