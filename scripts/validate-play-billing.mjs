import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

const root = resolve(import.meta.dirname, '..')
const text = (path) => readFileSync(resolve(root, path), 'utf8')
const packageJson = JSON.parse(text('package.json'))

assert.equal(Boolean(packageJson.dependencies?.stripe || packageJson.devDependencies?.stripe), false, 'Stripe must not be a runtime dependency')
assert.match(packageJson.dependencies?.['@capgo/native-purchases'] || '', /^\^?8\./, 'Capacitor 8 requires the maintained native-purchases v8 bridge')
for (const path of ['app/api/play-billing/catalog/route.js', 'app/api/play-billing/status/route.js', 'app/api/play-billing/verify/route.js', 'app/api/play-billing/rtdn/route.js', 'scripts/add-play-entitlements.sql']) assert.equal(existsSync(resolve(root, path)), true, `${path} is required`)
assert.match(text('app/api/generate/route.js'), /const userId = session\.user_id/)
assert.doesNotMatch(text('app/results/page.jsx'), /params\.get\('upgraded'\)/)
assert.match(text('scripts/add-play-entitlements.sql'), /purchase_token_hash TEXT NOT NULL UNIQUE/)
assert.match(text('lib/googlePlayVerifier.js'), /androidpublisher/)
assert.match(text('capacitor.config.ts'), /NEXT_PUBLIC_APP_URL/)
assert.match(text('lib/playBillingClient.js'), /NativePurchases\.purchaseProduct/)
assert.match(text('android/app/src/main/AndroidManifest.xml'), /com\.android\.vending\.BILLING/)

console.log('PLAY BILLING ARCHITECTURE VALIDATION OK')
