import { readFile } from 'node:fs/promises'
import pg from 'pg'

const requiredTables = [
  'profiles', 'sessions', 'reference_photos', 'generated_photos',
  'credit_ledger', 'play_entitlements', 'reports', 'analytics_events', 'device_limits',
]

const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL, ssl: { rejectUnauthorized: false } })
const client = await pool.connect()

try {
  const existing = await client.query(`
    SELECT tablename FROM pg_tables
    WHERE schemaname = 'public'
    ORDER BY tablename
  `)
  if (existing.rowCount > 0) {
    const expected = await client.query(`
      SELECT count(*)::int AS count FROM pg_tables
      WHERE schemaname = 'public' AND tablename = ANY($1::text[])
    `, [requiredTables])
    if (expected.rows[0].count !== requiredTables.length || existing.rowCount !== requiredTables.length) {
      console.log(`RAILWAY_MIGRATION_ABORTED_UNRECOGNIZED_TABLES=${existing.rowCount}`)
      process.exitCode = 2
    } else {
      console.log(`RAILWAY_MIGRATION_ALREADY_APPLIED_TABLES=${expected.rows[0].count}`)
    }
  } else {
    const migration = await readFile(new URL('../migrations/001_railway_postgres.sql', import.meta.url), 'utf8')
    await client.query('BEGIN')
    try {
      await client.query(migration)
      await client.query('COMMIT')
    } catch (error) {
      await client.query('ROLLBACK')
      throw error
    }
    const verified = await client.query(`
      SELECT count(*)::int AS count FROM pg_tables
      WHERE schemaname = 'public' AND tablename = ANY($1::text[])
    `, [requiredTables])
    if (verified.rows[0].count !== requiredTables.length) {
      throw new Error('Post-migration schema verification failed')
    }
    console.log(`RAILWAY_MIGRATION_APPLIED_TABLES=${verified.rows[0].count}`)
  }
} finally {
  client.release()
  await pool.end()
}
