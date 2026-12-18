import assert from 'node:assert/strict'

process.env.SESSION_OWNERSHIP_SECRET = 'test-only-session-ownership-secret-with-32-chars'
const { createSessionOwnership, hashOwnershipToken, ownerCookieName, requireSessionOwnership } = await import('../lib/sessionOwnership.js')

function fakeSupabase(session, authUser = null) {
  return {
    from: () => ({ select: () => ({ eq: () => ({ maybeSingle: async () => ({ data: session, error: null }) }) }) }),
    auth: { getUser: async () => ({ data: { user: authUser }, error: null }) },
  }
}

const sessionId = '11111111-1111-4111-8111-111111111111'
const ownership = createSessionOwnership()
const baseSession = {
  id: sessionId,
  user_id: 'anon_server_owned',
  owner_token_hash: ownership.tokenHash,
  owner_expires_at: new Date(Date.now() + 60_000).toISOString(),
}
const ownedRequest = new Request('http://local.test/api/photos', { headers: { cookie: `${ownerCookieName(sessionId)}=${ownership.token}` } })

assert.equal((await requireSessionOwnership(ownedRequest, fakeSupabase(baseSession), sessionId)).ok, true, 'anonymous owner is accepted')
assert.equal((await requireSessionOwnership(new Request('http://local.test'), fakeSupabase(baseSession), sessionId)).status, 401, 'missing token is denied')
assert.equal((await requireSessionOwnership(new Request('http://local.test', { headers: { cookie: `${ownerCookieName(sessionId)}=wrong` } }), fakeSupabase(baseSession), sessionId)).status, 403, 'non-owner is denied')
assert.equal((await requireSessionOwnership(ownedRequest, fakeSupabase({ ...baseSession, owner_expires_at: new Date(Date.now() - 1).toISOString() }), sessionId)).status, 401, 'expired token is denied')
const authenticatedSession = { ...baseSession, firebase_uid: 'firebase-user-id' }
const authRequest = new Request('http://local.test', { headers: { authorization: 'Bearer verified-access-token' } })
assert.equal((await requireSessionOwnership(authRequest, fakeSupabase(authenticatedSession, { uid: 'firebase-user-id' }), sessionId)).method, 'firebase_auth', 'verified matching authenticated user is accepted')
assert.equal((await requireSessionOwnership(authRequest, fakeSupabase(authenticatedSession, { uid: 'another-user' }), sessionId)).status, 401, 'authenticated non-owner still needs a valid session token')
assert.notEqual(hashOwnershipToken(ownership.token), ownership.token, 'database stores only a hash')
console.log('SESSION OWNERSHIP TESTS OK')
