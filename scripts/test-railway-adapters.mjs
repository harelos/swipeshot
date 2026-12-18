import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

const root = await mkdtemp(path.join(os.tmpdir(), 'swipeshot-storage-'))
process.env.DATABASE_URL = 'postgresql://not-used-by-this-test'
process.env.PRIVATE_IMAGE_STORAGE_PATH = root
process.env.SESSION_OWNERSHIP_SECRET = 'test-session-ownership-secret-with-32-characters'
process.env.PRIVATE_STORAGE_SIGNING_SECRET = 'test-private-storage-signing-secret-32-chars'
process.env.NEXT_PUBLIC_APP_URL = 'https://example.test'

const { railwayReadiness } = await import('../lib/railwayConfig.js')
const { createPrivateAssetToken, getPrivateObject, putPrivateObject, removePrivateObjects, verifyPrivateAssetToken } = await import('../lib/privateStorage.js')
const { verifyFirebaseIdToken } = await import('../lib/firebaseAuth.js')

assert.equal(railwayReadiness().ready, true)
await putPrivateObject('generated-photos', 'owner/session/photo.webp', Buffer.from('private-image'))
assert.equal((await getPrivateObject('generated-photos', 'owner/session/photo.webp')).toString(), 'private-image')
const token = createPrivateAssetToken('generated-photos', 'owner/session/photo.webp', 60)
assert.deepEqual(verifyPrivateAssetToken(token), { bucket: 'generated-photos', key: 'owner/session/photo.webp', variant: 'orig' })
assert.equal(verifyPrivateAssetToken(`${token}tampered`), null)
// No Firebase Admin credentials on the server = refuse (503), never treat as a guest.
await assert.rejects(verifyFirebaseIdToken('invalid-token'), { name: 'AuthUnavailableError' })
await assert.rejects(verifyFirebaseIdToken('expired-token'), { name: 'AuthUnavailableError' })
await removePrivateObjects('generated-photos', ['owner/session/photo.webp'])
await rm(root, { recursive: true, force: true })
console.log('RAILWAY ADAPTER TESTS OK')
