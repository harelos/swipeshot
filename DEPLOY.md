# Deployment guide

1. Host: one long-lived Node service (the in-process generation jobs and hourly cleanup need it; not serverless). Attach PostgreSQL (`DATABASE_URL`) and one persistent volume at `PRIVATE_IMAGE_STORAGE_PATH`.
2. Set the variables in `.env.example`. Server-only: Firebase Admin, database, Play service account, `SESSION_OWNERSHIP_SECRET`, `PRIVATE_STORAGE_SIGNING_SECRET`, `TURNSTILE_SECRET_KEY`, `RESEND_API_KEY`, `CRON_SECRET`. Nothing secret may start with `NEXT_PUBLIC_`.
3. Firebase console: enable the Anonymous sign-in provider (the free preview depends on it).
4. Migrations: `railway.json` runs `node scripts/migrate-railway.mjs` before each deploy; it applies only files not yet in `schema_migrations`. Review `002_packs_privacy.sql` before the first deploy.
5. Health: `/api/health` reports readiness and the last cleanup run. After deploy, check that `lastCleanupAt` moves within the hour.
6. Android: the shell must be rebuilt once (AAB) to ship `offline.html` and the `errorPath` setting; see `GOOGLE_PLAY_RELEASE.md`.

The app never trusts client-supplied user IDs, paid status or pack names. Ownership of an anonymous session is an HttpOnly token plus the verified Firebase uid.
