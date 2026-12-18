import pg from 'pg'

const pool = new pg.Pool({
  connectionString: process.env.DATABASE_URL,
  ssl: { rejectUnauthorized: false },
  connectionTimeoutMillis: 10_000,
})

try {
  await pool.query('SELECT 1')
  console.log('RAILWAY_POSTGRES_TUNNEL_SELECT_1=OK')
} catch (error) {
  console.log(`RAILWAY_POSTGRES_TUNNEL_SELECT_1=FAILED:${error.code || error.name}`)
  process.exitCode = 2
} finally {
  await pool.end()
}
