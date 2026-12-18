import { readdir, readFile } from 'node:fs/promises'
import pg from 'pg'

/**
 * Applies migrations/NNN_*.sql in order, once each, inside a transaction.
 * Every migration is written to be safe to re-run (IF NOT EXISTS).
 */
export async function migrate(client, { dir = new URL('../migrations/', import.meta.url), log = console.log } = {}) {
  await client.query('CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())')
  const applied = new Set((await client.query('SELECT name FROM schema_migrations')).rows.map((row) => row.name))
  const files = (await readdir(dir)).filter((name) => /^\d{3}_.+\.sql$/.test(name)).sort()
  for (const name of files) {
    if (applied.has(name)) continue
    const sql = await readFile(new URL(name, dir), 'utf8')
    await client.query('BEGIN')
    try {
      await client.query(sql)
      await client.query('INSERT INTO schema_migrations (name) VALUES ($1)', [name])
      await client.query('COMMIT')
      log(`MIGRATION_APPLIED=${name}`)
    } catch (error) {
      await client.query('ROLLBACK')
      throw new Error(`Migration ${name} failed: ${error.message}`)
    }
  }
  return files
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL, ssl: process.env.PGSSL === 'off' ? false : { rejectUnauthorized: false } })
  const client = await pool.connect()
  try { await migrate(client) } finally { client.release(); await pool.end() }
}
