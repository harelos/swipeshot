# ProfileMuse server for any Docker/Podman host (Contabo since 19.12.2026; Railway used Nixpacks).
# NEXT_PUBLIC_* values are baked into the client bundle at build time: pass them as build args.
FROM docker.io/library/node:22-bookworm-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
ARG NEXT_PUBLIC_APP_URL
ARG NEXT_PUBLIC_FIREBASE_API_KEY
ARG NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN
ARG NEXT_PUBLIC_FIREBASE_PROJECT_ID
ARG NEXT_PUBLIC_FIREBASE_APP_ID
ARG NEXT_PUBLIC_TURNSTILE_SITE_KEY
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build && npm prune --omit=dev

FROM docker.io/library/node:22-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000
COPY --from=build /app /app
RUN mkdir -p /data/private && chown -R node:node /data
USER node
EXPOSE 3000
# Same order as railway.json: migrations first, then the server.
CMD ["sh", "-c", "node scripts/migrate-railway.mjs && exec npx next start -p ${PORT}"]
