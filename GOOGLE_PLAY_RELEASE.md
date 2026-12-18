# ProfileMuse Android and Google Play Billing

## Architecture

ProfileMuse is a Next.js/Railway app with Railway Postgres as its application backend. The Android shell uses Capacitor and the maintained `@capgo/native-purchases` bridge (Google Play Billing Library 8.x). Product IDs are loaded from the server-side `PLAY_BILLING_PRODUCTS_JSON` configuration. They are identifiers, not secrets.

The app never unlocks a tier from a query parameter or client callback. Android sends a Play purchase token to `/api/play-billing/verify`; the server verifies it with the Google Play Developer API, persists only a SHA-256 token reference, updates Railway entitlement state, then acknowledges or consumes the purchase. Google Pub/Sub RTDN calls `/api/play-billing/rtdn` with OIDC so cancellation, renewal, expiry, and restoration are re-verified server-side.

## Required configuration

Set these server-side values in the hosting provider. Do not prefix service credentials with `NEXT_PUBLIC_` and do not put them in the Android app.

- `NEXT_PUBLIC_APP_URL`: deployed ProfileMuse HTTPS URL.
- `GOOGLE_PLAY_PACKAGE_ID`: `com.tigerbrandsglobal.profilemuse`, after confirming that ID in Play Console.
- `PLAY_BILLING_PRODUCTS_JSON`: product catalog, for example `{"products":[{"id":"starter_monthly","type":"subs","tier":"starter","basePlanId":"monthly"}]}`.
- `GOOGLE_PLAY_SERVICE_ACCOUNT_JSON_BASE64`: Base64-encoded Google service-account JSON with Android Publisher access.
- `GOOGLE_PLAY_RTDN_AUDIENCE` and `GOOGLE_PLAY_RTDN_PUSH_SERVICE_ACCOUNT`: Pub/Sub authenticated-push configuration.

Apply `migrations/001_railway_postgres.sql` after review, before enabling billing.

## Android release

1. Confirm the deployed HTTPS app URL responds correctly and set it in the environment.
2. Run `npm run android:sync` to copy the real configured URL and native-purchases bridge into the Android shell.
3. Create or retain the Play Console app for package `com.tigerbrandsglobal.profilemuse`, then give the configured Android Publisher service account access to that app.
4. Create matching subscriptions/one-time products and place their exact IDs/base-plan IDs in `PLAY_BILLING_PRODUCTS_JSON`; the API intentionally returns `503` until this is done.
5. Build `npm run android:release`; it creates/uses the owner-DPAPI-protected ProfileMuse upload key and writes the signed AAB to `android/app/build/outputs/bundle/release/app-release.aab`.
6. Upload that AAB to Play internal testing, add a license tester, then validate a real purchase and restore flow from the Play-installed app before production rollout.

The repository intentionally does not upload to Google Play or create Console products. Those Console actions establish the package ownership and the exact public billing identifiers used by the server catalog.
