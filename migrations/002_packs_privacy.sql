-- 002: one-time photo packs, free-preview gate signals, cleanup log.
-- Review and apply through Railway only (scripts/migrate-railway.mjs runs files in order).

-- One-time packs replace monthly subscriptions. Credits never reset.
ALTER TABLE profiles ADD COLUMN IF NOT EXISTS pack TEXT;
ALTER TABLE profiles ADD COLUMN IF NOT EXISTS photo_credits INTEGER NOT NULL DEFAULT 0;
ALTER TABLE profiles ADD COLUMN IF NOT EXISTS regen_until TIMESTAMPTZ;
ALTER TABLE profiles ADD COLUMN IF NOT EXISTS addons TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE profiles ADD COLUMN IF NOT EXISTS email_opt_in BOOLEAN NOT NULL DEFAULT false;

ALTER TABLE play_entitlements ADD COLUMN IF NOT EXISTS credits_granted INTEGER NOT NULL DEFAULT 0;
ALTER TABLE play_entitlements ADD COLUMN IF NOT EXISTS session_id UUID;

ALTER TABLE generated_photos ADD COLUMN IF NOT EXISTS vibe TEXT;
ALTER TABLE generated_photos ADD COLUMN IF NOT EXISTS is_preview BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE generated_photos ADD COLUMN IF NOT EXISTS preview_rank INTEGER;

ALTER TABLE sessions ADD COLUMN IF NOT EXISTS pack TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS generation_status TEXT;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS generation_target INTEGER NOT NULL DEFAULT 0;
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS addon_from INTEGER;

-- Selfies: 23 h expiry + hourly cleanup = deleted within 24 h.
ALTER TABLE reference_photos ALTER COLUMN expires_at SET DEFAULT now() + interval '23 hours';
CREATE INDEX IF NOT EXISTS idx_reference_photos_expiry ON reference_photos(expires_at);
CREATE INDEX IF NOT EXISTS idx_reference_photos_created ON reference_photos(created_at);

-- Free-preview gate: uid, device cookie, device hash + IP.
ALTER TABLE device_limits ADD COLUMN IF NOT EXISTS device_hash TEXT;
ALTER TABLE device_limits ADD COLUMN IF NOT EXISTS firebase_uid TEXT;
CREATE INDEX IF NOT EXISTS idx_device_limits_uid ON device_limits(firebase_uid);
CREATE INDEX IF NOT EXISTS idx_device_limits_hash_ip ON device_limits(device_hash, ip_address);
CREATE INDEX IF NOT EXISTS idx_device_limits_ip_day ON device_limits(ip_address, last_generation_date);

CREATE TABLE IF NOT EXISTS cleanup_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  trigger TEXT NOT NULL,
  started_at TIMESTAMPTZ NOT NULL,
  finished_at TIMESTAMPTZ NOT NULL,
  deleted_refs INTEGER NOT NULL DEFAULT 0,
  deleted_sessions INTEGER NOT NULL DEFAULT 0,
  deleted_generated INTEGER NOT NULL DEFAULT 0,
  errors INTEGER NOT NULL DEFAULT 0,
  error_sample TEXT
);
CREATE INDEX IF NOT EXISTS idx_cleanup_runs_started ON cleanup_runs(started_at DESC);

CREATE TABLE IF NOT EXISTS email_requests (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID REFERENCES sessions(id) ON DELETE CASCADE,
  email TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
