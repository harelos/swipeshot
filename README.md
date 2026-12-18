# ProfileMuse

ProfileMuse turns 4–6 selfies into candid, 35mm-style dating photos. It runs as one Next.js service (Railway-style: one long-lived Node server, PostgreSQL, a private mounted volume for images) and an Android shell (Capacitor) that loads the hosted app.

## Flow

1. Landing: before/after slider, one CTA ("Create My Free Preview").
2. Three taps: who + age vibe → pick 3 of 6 vibes → 4–6 selfies, checked on the phone (resolution, light, sharpness, duplicates).
3. Free preview: 4 photos. One is shown with a small burned-in watermark; three are sent only as a tiny blurred copy (the real file never leaves the server until a pack is bought).
4. One-time Google Play packs (no subscriptions): Starter $9.99 (12 HD), Full Profile Refresh $24.99 (36 HD, 8 vibes, bio + prompts + photo order), Studio VIP $49.99 (80 photos, 4K with an upscaler, unlimited new takes for 7 days, fair use 40/day). One honest add-on after purchase: +15 Travel & Beach photos, $7.99. The 4 previews count toward the pack size.

## Security model

- No shared API key. Every `/api` call carries a Firebase ID token (anonymous sessions allowed for the free preview), verified server-side with `checkRevoked`. No Firebase Admin credentials = 503, never "guest".
- Rate limits per uid, device hash and IP (`lib/requestGuard.js`). Cloudflare Turnstile on anonymous session start; missing secret in production = refused.
- Free preview: once per uid, device cookie, and device hash on the same IP; 3 per IP a day; a database error blocks it.
- Selfies: `expires_at` = upload + 23 h, plus a backstop by `created_at`; an hourly in-process cleanup (`instrumentation.js`) deletes them and logs each run to `cleanup_runs`. `/api/cleanup` also works from an outside cron with `Authorization: Bearer $CRON_SECRET` (16+ chars; unset = 503).
- Paid photos are kept 30 days, free previews 24 h.
- Android: if the hosted app is down or offline, the WebView shows the bundled `public/offline.html` (Capacitor `server.errorPath`), which retries `/api/health` every 15 s.

## Local checks

The server tests start a throwaway PostgreSQL from `embedded-postgres`, installed outside the repo:
`npm i --prefix /tmp/pm-pg embedded-postgres@17.6.0-beta.15` then `PM_TEST_PG_HOME=/tmp/pm-pg`.

```text
node --test tests/server.test.mjs      # 29 tests on a real embedded PostgreSQL
npm run test:session-ownership
npm run test:image-moderation
npm run test:play-billing
npm run test:native-billing
npm run test:railway-adapters
npm run build
```

## Configuration

Every name is in `.env.example`. Migrations in `migrations/` are applied in order by `scripts/migrate-railway.mjs` (tracked in `schema_migrations`). Never store image files in public static paths.
