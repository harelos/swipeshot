// node --test tests/voided.test.mjs   (real Postgres via tests/pg.mjs; Play API is a stand-in, no network)
// Owner 19.12 launch A: "enable refund notifications". Pub/Sub needs the Google console, so the server also reads
// Play's Voided Purchases API every hour. These tests fail if a refund stops taking back unspent photos, or takes twice.
import { test, before, after } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'
import pg from 'pg'
import { startPostgres } from './pg.mjs'

let PG, pool, db, ent, voided, tok
before(async () => {
  PG = await startPostgres()
  Object.assign(process.env, {
    DATABASE_URL: PG.url, PRIVATE_IMAGE_STORAGE_PATH: mkdtempSync(join(tmpdir(), 'pm-store-')),
    SESSION_OWNERSHIP_SECRET: 'test-ownership-secret-0123456789-abcdef', PRIVATE_STORAGE_SIGNING_SECRET: 'test-asset-secret-0123456789-abcdefgh',
    NEXT_PUBLIC_APP_URL: 'https://app.test', GOOGLE_PLAY_PACKAGE_ID: 'com.tigerbrandsglobal.profilemuse',
    PLAY_BILLING_PRODUCTS_JSON: JSON.stringify({ products: [{ id: 'pm_pack_starter', type: 'inapp', sku: 'starter' }, { id: 'pm_pack_vip', type: 'inapp', sku: 'vip' }] }),
  })
  pool = new pg.Pool({ connectionString: PG.url })
  const { migrate } = await import('../scripts/migrate-railway.mjs')
  const c = await pool.connect(); await migrate(c, { log: () => {} }); c.release()
  db = (await import('../lib/railwayClient.js')).railwayAdmin()
  ent = await import('../lib/playEntitlements.js')
  voided = await import('../lib/voidedPurchases.js')
  tok = (await import('../lib/googlePlayVerifier.js')).purchaseTokenHash
})
after(async () => { await pool?.end(); await PG?.stop() })
const q = (s, a) => pool.query(s, a)
const credits = async (id) => (await q('SELECT photo_credits FROM profiles WHERE id=$1', [id])).rows[0].photo_credits

async function buyer(sku = 'starter') {
  const { rows } = await q("INSERT INTO profiles (tier) VALUES ('free') RETURNING id")
  const profile = (await q('SELECT * FROM profiles WHERE id=$1', [rows[0].id])).rows[0]
  const purchaseToken = 'pt-' + randomUUID()
  await ent.applyPlayEntitlement(db, { profile, product: { id: `pm_pack_${sku}`, type: 'inapp', sku }, tokenHash: tok(purchaseToken), verification: { status: 'active', paid: true, orderId: 'GPA.' + randomUUID() } })
  return { id: profile.id, purchaseToken }
}
// A stand-in for googleapis' androidpublisher: pages of voided purchases.
const fakeApi = (pages, calls = []) => ({ purchases: { voidedpurchases: { list: async (args) => { calls.push(args); const i = args.token ? Number(args.token) : 0; return { data: { voidedPurchases: pages[i], tokenPagination: i + 1 < pages.length ? { nextPageToken: String(i + 1) } : undefined } } } } } })

test('hourly check: a refunded pack loses only its unspent photos, once', async () => {
  const a = await buyer('starter')
  assert.equal(await credits(a.id), 12)
  await q('UPDATE profiles SET photo_credits = 7 WHERE id=$1', [a.id]) // 5 photos already made
  const api = fakeApi([[{ purchaseToken: a.purchaseToken, orderId: 'GPA.x', kind: 'androidpublisher#voidedPurchase' }]])
  const first = await voided.pollVoidedPurchases(db, { api, packageName: 'com.tigerbrandsglobal.profilemuse' })
  assert.deepEqual([first.seen, first.revoked], [1, 1])
  assert.equal(await credits(a.id), 0)
  const status = (await q('SELECT status FROM play_entitlements WHERE purchase_token_hash=$1', [tok(a.purchaseToken)])).rows[0].status
  assert.equal(status, 'revoked')
  // the same refund reported again next hour (and by an RTDN push) takes nothing more
  await q('UPDATE profiles SET photo_credits = 3 WHERE id=$1', [a.id])
  const second = await voided.pollVoidedPurchases(db, { api, packageName: 'com.tigerbrandsglobal.profilemuse' })
  assert.equal(second.already, 1); assert.equal(second.revoked, 0)
  assert.equal(await voided.revokeVoidedPurchase(db, { purchaseToken: a.purchaseToken }), 'already')
  assert.equal(await credits(a.id), 3)
})

test('hourly check: reads every page, ignores purchases we never granted, leaves other buyers alone', async () => {
  const b = await buyer('vip'), c = await buyer('starter')
  const calls = []
  const api = fakeApi([[{ purchaseToken: 'pt-stranger' }], [{ purchaseToken: b.purchaseToken }]], calls)
  const now = new Date('2026-12-19T12:00:00Z')
  const r = await voided.pollVoidedPurchases(db, { api, packageName: 'com.tigerbrandsglobal.profilemuse', now })
  assert.deepEqual([r.seen, r.unknown, r.revoked], [2, 1, 1])
  assert.equal(calls.length, 2)
  assert.equal(calls[0].startTime, String(now.getTime() - 7 * 86400000))
  assert.equal(await credits(b.id), 0)
  assert.equal(await credits(c.id), 12)
})

test('schedule does not start without the Play service account (no silent half-config)', async () => {
  const keep = process.env.GOOGLE_PLAY_SERVICE_ACCOUNT_JSON_BASE64; delete process.env.GOOGLE_PLAY_SERVICE_ACCOUNT_JSON_BASE64
  assert.equal(voided.startVoidedSchedule(), false)
  if (keep) process.env.GOOGLE_PLAY_SERVICE_ACCOUNT_JSON_BASE64 = keep
})
