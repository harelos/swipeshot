import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

const root = resolve(import.meta.dirname, '..')
const read = (file) => readFileSync(resolve(root, file), 'utf8')
const packageJson = JSON.parse(read('package.json'))

assert.match(packageJson.dependencies['@capgo/native-purchases'], /^\^8\./)
const client = read('lib/playBillingClient.js')
assert.match(client, /NativePurchases\.isBillingSupported/)
assert.match(client, /NativePurchases\.purchaseProduct/)
assert.match(client, /autoAcknowledgePurchases: false/)
assert.match(client, /NativePurchases\.restorePurchases/)
assert.match(client, /transactionUpdated/)
assert.match(read('android/app/src/main/AndroidManifest.xml'), /com\.android\.vending\.BILLING/)
console.log('NATIVE PLAY BILLING VALIDATION OK')
