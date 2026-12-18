import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'

const root = resolve(import.meta.dirname, '..')
const read = (path) => readFile(resolve(root, path), 'utf8')

const [route, results, migration, seed] = await Promise.all([
  read('app/api/register/route.js'),
  read('app/results/page.jsx'),
  read('scripts/add-email-identity.sql'),
  read('scripts/seed-db.sql'),
])

assert.match(route, /rpc\('register_email_identity'/)
assert.match(route, /!identity\?\.profile_id/)
assert.match(route, /normalizedEmail/)
assert.match(results, /anonymousId: useSessionStore\.getState\(\)\.getUserId\(\)/)
assert.match(results, /!response\.ok \|\| !data\.userId/)
assert.match(migration, /FOR UPDATE/)
assert.match(migration, /ON CONFLICT \(email\) DO NOTHING/)
assert.match(migration, /SET user_id = v_profile_id::TEXT/)
assert.match(migration, /GRANT EXECUTE[\s\S]*service_role/)
assert.match(seed, /id\s+UUID DEFAULT gen_random_uuid\(\) PRIMARY KEY/)
assert.match(seed, /email\s+TEXT UNIQUE/)

console.log('EMAIL IDENTITY VALIDATION OK')
