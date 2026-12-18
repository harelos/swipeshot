-- ProfileMuse Railway Postgres schema. Review and apply through Railway only.
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS profiles (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  firebase_uid TEXT UNIQUE,
  email TEXT UNIQUE,
  tier TEXT NOT NULL DEFAULT 'free',
  is_paid BOOLEAN NOT NULL DEFAULT false,
  billing_source TEXT,
  entitlement_status TEXT NOT NULL DEFAULT 'free',
  entitlement_updated_at TIMESTAMPTZ,
  credits_remaining INTEGER NOT NULL DEFAULT 0,
  credits_monthly INTEGER NOT NULL DEFAULT 0,
  credits_used_this_month INTEGER NOT NULL DEFAULT 0,
  credits_reset_date DATE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sessions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id TEXT NOT NULL,
  firebase_uid TEXT,
  owner_token_hash TEXT NOT NULL,
  owner_expires_at TIMESTAMPTZ NOT NULL,
  physical_profile JSONB,
  personality_profile JSONB,
  photo_goal TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  expires_at TIMESTAMPTZ NOT NULL DEFAULT now() + interval '24 hours'
);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_firebase_uid ON sessions(firebase_uid);
CREATE INDEX IF NOT EXISTS idx_sessions_expiry ON sessions(expires_at);

CREATE TABLE IF NOT EXISTS reference_photos (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL,
  storage_path TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  expires_at TIMESTAMPTZ NOT NULL DEFAULT now() + interval '24 hours'
);
CREATE INDEX IF NOT EXISTS idx_reference_photos_session ON reference_photos(session_id);

CREATE TABLE IF NOT EXISTS generated_photos (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL,
  storage_path TEXT NOT NULL,
  scene_type TEXT,
  camera_profile TEXT,
  scene_text TEXT,
  is_watermarked BOOLEAN NOT NULL DEFAULT false,
  is_locked BOOLEAN NOT NULL DEFAULT false,
  reported BOOLEAN NOT NULL DEFAULT false,
  revision_of UUID REFERENCES generated_photos(id),
  revision_number INTEGER NOT NULL DEFAULT 0,
  replicate_url TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_generated_photos_session ON generated_photos(session_id, created_at);

CREATE TABLE IF NOT EXISTS credit_ledger (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), user_id TEXT NOT NULL, session_id UUID REFERENCES sessions(id) ON DELETE SET NULL,
  amount INTEGER NOT NULL, reason TEXT NOT NULL, balance INTEGER NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS play_entitlements (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), profile_id UUID NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
  source TEXT NOT NULL, product_id TEXT NOT NULL, product_type TEXT NOT NULL, tier TEXT NOT NULL,
  purchase_token_hash TEXT UNIQUE NOT NULL, order_id_hash TEXT, status TEXT NOT NULL, is_paid BOOLEAN NOT NULL,
  expires_at TIMESTAMPTZ, last_verified_at TIMESTAMPTZ NOT NULL DEFAULT now(), created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS reports (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), reporter_user_id TEXT NOT NULL, content_type TEXT NOT NULL,
  content_id UUID NOT NULL, reason TEXT, reviewed BOOLEAN NOT NULL DEFAULT false, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS analytics_events (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), event TEXT NOT NULL, user_id TEXT, session_id UUID,
  ip_address TEXT, user_agent TEXT, meta JSONB, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS device_limits (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(), device_id TEXT UNIQUE NOT NULL, ip_address TEXT,
  free_generations_today INTEGER NOT NULL DEFAULT 0, total_generations INTEGER NOT NULL DEFAULT 0,
  last_generation_date DATE, blocked BOOLEAN NOT NULL DEFAULT false, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
