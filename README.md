# ProfileMuse

ProfileMuse runs on Railway: a Next.js API service, Railway PostgreSQL, and a private mounted volume for reference and generated images. Firebase Authentication provides identity; Railway verifies Firebase ID tokens and owns profiles, sessions, credits, reports, and Google Play entitlements.

## Local checks

```text
npm run test:session-ownership
npm run test:image-moderation
npm run test:play-billing
npm run build
```

## Required Railway configuration

Set the names listed in `.env.example` as Railway service variables. In particular, provide `DATABASE_URL`, mount the private volume at `PRIVATE_IMAGE_STORAGE_PATH`, configure `SESSION_OWNERSHIP_SECRET` and `PRIVATE_STORAGE_SIGNING_SECRET`, then add the Firebase Admin and public web configuration.

Never store image files in public static paths. Apply `migrations/001_railway_postgres.sql` only after reviewing it against the Railway database.
