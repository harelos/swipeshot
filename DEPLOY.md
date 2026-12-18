# Railway deployment guide

1. Link this directory to the ProfileMuse Railway project and attach the Next.js service.
2. Provision Railway PostgreSQL and set its private `DATABASE_URL` on the API service.
3. Attach one persistent volume to the API service at `/data/swipeshot-images`; set `PRIVATE_IMAGE_STORAGE_PATH` to that path.
4. Set all required variables from `.env.example`. Keep Firebase Admin credentials, Railway database credentials, Play service-account JSON, and signing secrets server-only.
5. Review and apply `migrations/001_railway_postgres.sql` through Railway Postgres. Do not run it automatically against production.
6. Build with `npm run build`; deploy only after the readiness endpoint and private-volume checks are healthy.

The app never trusts client-supplied user IDs, entitlement flags, or paid status. Anonymous access uses an HttpOnly ownership token; Firebase ID tokens are verified server-side and map to Railway Postgres profiles.
