-- Server-verifiable ownership for anonymous and authenticated ProfileMuse sessions.
-- Run after seed-db.sql and before deploying the matching API code.
BEGIN;

ALTER TABLE public.sessions
  ADD COLUMN IF NOT EXISTS owner_token_hash TEXT,
  ADD COLUMN IF NOT EXISTS owner_expires_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_sessions_owner_expiry ON public.sessions(owner_expires_at);

-- Existing sessions predate ownership cookies. Expire them rather than granting
-- unauthenticated access; a user can safely begin a new session.
UPDATE public.sessions
SET owner_expires_at = COALESCE(owner_expires_at, created_at)
WHERE owner_token_hash IS NULL;

COMMIT;
