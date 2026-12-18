import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { spawnSync } from 'node:child_process'

const root = resolve(import.meta.dirname, '..')
const envPath = resolve(root, '.env.local')
const values = !existsSync(envPath) ? {} : Object.fromEntries(readFileSync(envPath, 'utf8').split(/\r?\n/).flatMap((line) => {
  const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/)
  return match ? [[match[1], match[2].trim().replace(/^['"]|['"]$/g, '')]] : []
}))
const appUrl = process.env.NEXT_PUBLIC_APP_URL || values.NEXT_PUBLIC_APP_URL
if (!appUrl || !/^https:\/\//.test(appUrl) || /YOUR-APP/i.test(appUrl)) throw new Error('Set NEXT_PUBLIC_APP_URL to the deployed HTTPS app URL before Android sync.')

// The offline screen inside the APK needs the live URL to check /api/health and return.
writeFileSync(resolve(root, 'public', 'offline-config.js'), `// Written by scripts/android-sync.mjs\nwindow.PM_APP_URL = ${JSON.stringify(appUrl.replace(/\/$/, ''))}\n`)

const cap = resolve(root, 'node_modules', '.bin', process.platform === 'win32' ? 'cap.cmd' : 'cap')
const environment = { ...process.env, NEXT_PUBLIC_APP_URL: appUrl }
const run = (args) => {
  const result = spawnSync(cap, args, { cwd: root, env: environment, stdio: 'inherit', shell: process.platform === 'win32' })
  if (result.status !== 0) process.exit(result.status || 1)
}

if (!existsSync(resolve(root, 'android'))) run(['add', 'android'])
run(['sync', 'android'])
