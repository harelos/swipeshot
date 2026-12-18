import { Pool } from 'pg'
import { createPrivateAssetToken, putPrivateObject, removePrivateObjects } from './privateStorage.js'
import { railwayConfig } from './railwayConfig.js'
import { verifyFirebaseIdToken } from './firebaseAuth.js'

let pool
function db() {
  if (!pool) pool = new Pool({ connectionString: railwayConfig().databaseUrl, ssl: process.env.NODE_ENV === 'production' ? { rejectUnauthorized: false } : undefined })
  return pool
}
const TABLES = new Set(['profiles', 'sessions', 'reference_photos', 'generated_photos', 'reports', 'device_limits', 'credit_ledger', 'analytics_events', 'play_entitlements', 'cleanup_runs', 'email_requests'])
function failure(error) { return { data: null, error: { message: error?.message || 'Database operation failed' } } }

class Query {
  constructor(table) { if (!TABLES.has(table)) throw new Error('Invalid table'); this.table = table; this.filters = []; this.mode = 'select'; this.columns = '*'; this.payload = null; this.returnRows = false; this.sort = null }
  select(columns = '*') { this.columns = columns; this.returnRows = true; return this }
  eq(column, value) { this.filters.push([column, '=', value]); return this }
  lt(column, value) { this.filters.push([column, '<', value]); return this }
  gt(column, value) { this.filters.push([column, '>', value]); return this }
  order(column, options = {}) { this.sort = [column, options.ascending === false ? 'DESC' : 'ASC']; return this }
  insert(payload) { this.mode = 'insert'; this.payload = payload; return this }
  update(payload) { this.mode = 'update'; this.payload = payload; return this }
  upsert(payload, options = {}) { this.mode = 'upsert'; this.payload = payload; this.conflict = String(options.onConflict || '').split(',').filter(Boolean); return this }
  delete() { this.mode = 'delete'; return this }
  single() { return this.execute(true) }
  maybeSingle() { return this.execute(true) }
  then(resolve, reject) { return this.execute(false).then(resolve, reject) }
  async execute(single) {
    try {
      const values = []; const where = this.filters.map(([column, op, value]) => { values.push(value); return `"${column}" ${op} $${values.length}` }).join(' AND ')
      let sql
      if (this.mode === 'select') sql = `SELECT ${this.columns === '*' ? '*' : this.columns.split(',').map((c) => `"${c.trim()}"`).join(',')} FROM "${this.table}"${where ? ` WHERE ${where}` : ''}${this.sort ? ` ORDER BY "${this.sort[0]}" ${this.sort[1]}` : ''}`
      if (this.mode === 'insert') { const row = this.payload; const columns = Object.keys(row); values.push(...columns.map((key) => row[key])); sql = `INSERT INTO "${this.table}" (${columns.map((c) => `"${c}"`).join(',')}) VALUES (${columns.map((_, i) => `$${i + 1}`).join(',')})${this.returnRows ? ' RETURNING *' : ''}` }
      if (this.mode === 'update') { const columns = Object.keys(this.payload); const setValues = columns.map((key) => this.payload[key]); const filterValues = this.filters.map(([, , value]) => value); const offset = setValues.length; const clauses = this.filters.map(([column, op], index) => `"${column}" ${op} $${offset + index + 1}`).join(' AND '); sql = `UPDATE "${this.table}" SET ${columns.map((c, i) => `"${c}"=$${i + 1}`).join(',')}${clauses ? ` WHERE ${clauses}` : ''}${this.returnRows ? ' RETURNING *' : ''}`; values.splice(0, values.length, ...setValues, ...filterValues) }
      if (this.mode === 'upsert') { const row = this.payload; const columns = Object.keys(row); values.push(...columns.map((key) => row[key])); const conflict = this.conflict?.map((column) => `"${column}"`).join(','); const updates = columns.filter((column) => !this.conflict?.includes(column)).map((column) => `"${column}"=EXCLUDED."${column}"`).join(','); sql = `INSERT INTO "${this.table}" (${columns.map((c) => `"${c}"`).join(',')}) VALUES (${columns.map((_, i) => `$${i + 1}`).join(',')}) ON CONFLICT (${conflict}) DO UPDATE SET ${updates}${this.returnRows ? ' RETURNING *' : ''}` }
      if (this.mode === 'delete') sql = `DELETE FROM "${this.table}"${where ? ` WHERE ${where}` : ''}`
      const result = await db().query(sql, values)
      const rows = result.rows || []
      return { data: single ? (rows[0] || null) : rows, error: null }
    } catch (error) { return failure(error) }
  }
}

export function railwayAdmin() {
  return {
    from: (table) => new Query(table),
    storage: { from: (bucket) => ({
      upload: async (key, buffer) => { try { await putPrivateObject(bucket, key, buffer); return { error: null } } catch (error) { return { error: { message: error.message } } } },
      remove: async (keys) => { try { await removePrivateObjects(bucket, keys); return { error: null } } catch (error) { return { error: { message: error.message } } } },
      createSignedUrl: async (key, seconds, variant = 'orig') => { const base = railwayConfig().appUrl; if (!base) return { data: null, error: { message: 'NEXT_PUBLIC_APP_URL is required for private assets' } }; return { data: { signedUrl: `${base}/api/private-assets?token=${encodeURIComponent(createPrivateAssetToken(bucket, key, seconds, variant))}` }, error: null } },
    }) },
    auth: { getUser: async (token) => ({ data: { user: await verifyFirebaseIdToken(token) }, error: null }) },
    rpc: async (name, args) => {
      if (name === 'adjust_credits') {
        // One atomic statement: never below zero, safe under concurrent requests.
        try {
          const result = await db().query('UPDATE profiles SET photo_credits = photo_credits + $1, updated_at = now() WHERE id = $2 AND photo_credits + $1 >= 0 RETURNING photo_credits', [args.p_amount, args.p_profile_id])
          return { data: result.rows[0] || null, error: null }
        } catch (error) { return failure(error) }
      }
      if (name === 'claim_entitlement_grant') {
        // Only the first caller for a purchase token gets true.
        try {
          const result = await db().query('UPDATE play_entitlements SET credits_granted = $1 WHERE purchase_token_hash = $2 AND credits_granted = 0 AND is_paid = true RETURNING id', [args.p_credits, args.p_token_hash])
          return { data: result.rowCount === 1, error: null }
        } catch (error) { return failure(error) }
      }
      if (name !== 'register_email_identity') return failure(new Error('Unsupported database function'))
      const client = await db().connect()
      try {
        await client.query('BEGIN')
        const sessionResult = await client.query('SELECT user_id FROM sessions WHERE id=$1 FOR UPDATE', [args.p_session_id])
        const session = sessionResult.rows[0]
        if (!session) throw new Error('session_not_found')
        if (session.user_id !== args.p_anonymous_user_id) throw new Error('session_already_linked')
        const email = String(args.p_email || '').trim().toLowerCase()
        let profileResult = await client.query('SELECT id FROM profiles WHERE email=$1', [email])
        let existing = Boolean(profileResult.rows[0])
        if (!existing) profileResult = await client.query("INSERT INTO profiles (email, tier) VALUES ($1, 'free') RETURNING id", [email])
        const profileId = profileResult.rows[0].id
        await client.query('UPDATE sessions SET user_id=$1 WHERE id=$2', [profileId, args.p_session_id])
        await client.query('COMMIT')
        return { data: [{ profile_id: profileId, existing }], error: null }
      } catch (error) { await client.query('ROLLBACK'); return failure(error) } finally { client.release() }
    },
  }
}

export async function railwayHealthcheck() { await db().query('SELECT 1'); return true }
