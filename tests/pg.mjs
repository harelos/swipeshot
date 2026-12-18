// Test-only: a throwaway real Postgres (embedded-postgres, installed outside the repo).
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'

const PG_HOME = process.env.PM_TEST_PG_HOME || '/tmp/pm-1812/pg'

export async function startPostgres() {
  const require = createRequire(join(PG_HOME, 'package.json'))
  const mod = await import(require.resolve('embedded-postgres'))
  const EmbeddedPostgres = mod.default || mod
  const dir = mkdtempSync(join(tmpdir(), 'pm-pg-'))
  const port = 54000 + Math.floor(Math.random() * 900)
  const pg = new EmbeddedPostgres({ databaseDir: dir, user: 'pm', password: 'pm-test', port, persistent: false, onLog: () => {}, onError: () => {} })
  await pg.initialise()
  await pg.start()
  await pg.createDatabase('pm')
  return {
    url: `postgresql://pm:pm-test@127.0.0.1:${port}/pm`,
    async stop() { await pg.stop(); rmSync(dir, { recursive: true, force: true }) },
  }
}
