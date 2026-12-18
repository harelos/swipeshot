-- ProfileMuse — Complete Database Schema
-- Run this entire block in Supabase SQL Editor (once, on a fresh project)

-- ─── TABLES ───────────────────────────────────────────────────────────────────

-- Device tracking for anti-abuse (free tier limiting)
CREATE TABLE public.device_limits (
  id                      UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  device_id               TEXT UNIQUE NOT NULL,
  ip_address              TEXT,
  free_generations_today   INT DEFAULT 0,
  total_generations        INT DEFAULT 0,
  last_generation_date     DATE,
  blocked                  BOOLEAN DEFAULT false,
  created_at              TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_device_limits_device_id ON public.device_limits(device_id);
CREATE INDEX idx_device_limits_ip ON public.device_limits(ip_address);

CREATE TABLE public.profiles (
  id                        UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  email                     TEXT UNIQUE,
  tier                      TEXT DEFAULT 'free' CHECK (tier IN ('free', 'premium', 'premium_plus')),
  sessions_today            INT DEFAULT 0,
  last_session_date         DATE,
  age_confirmed             BOOLEAN DEFAULT false,
  watermark_disclosure_seen BOOLEAN DEFAULT false,
  created_at                TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE public.sessions (
  id                  UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id             TEXT NOT NULL,  -- TEXT to allow anon sessions
  physical_profile    JSONB,
  personality_profile JSONB,
  photo_goal          TEXT,
  status              TEXT DEFAULT 'pending' CHECK (status IN ('pending','generating','complete','failed')),
  owner_token_hash    TEXT,
  owner_expires_at    TIMESTAMPTZ,
  created_at          TIMESTAMPTZ DEFAULT NOW(),
  expires_at          TIMESTAMPTZ DEFAULT NOW() + INTERVAL '24 hours'
);

CREATE TABLE public.reference_photos (
  id           UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  session_id   UUID REFERENCES public.sessions(id) ON DELETE CASCADE,
  user_id      TEXT NOT NULL,
  storage_path TEXT NOT NULL,
  created_at   TIMESTAMPTZ DEFAULT NOW(),
  expires_at   TIMESTAMPTZ DEFAULT NOW() + INTERVAL '24 hours'
);

CREATE TABLE public.generated_photos (
  id             UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  session_id     UUID REFERENCES public.sessions(id) ON DELETE CASCADE,
  user_id        TEXT NOT NULL,
  storage_path   TEXT NOT NULL,
  scene_type     TEXT,
  camera_profile TEXT,
  is_watermarked BOOLEAN DEFAULT false,
  is_locked      BOOLEAN DEFAULT false,
  reported       BOOLEAN DEFAULT false,
  created_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE public.reports (
  id                 UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  reporter_user_id   TEXT,
  content_type       TEXT CHECK (content_type IN ('photo', 'audit_feedback')),
  content_id         UUID,
  reason             TEXT,
  reviewed           BOOLEAN DEFAULT false,
  created_at         TIMESTAMPTZ DEFAULT NOW()
);

-- ─── ROW LEVEL SECURITY ────────────────────────────────────────────────────────

ALTER TABLE public.profiles        ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.sessions        ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reference_photos ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.generated_photos ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reports         ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.device_limits   ENABLE ROW LEVEL SECURITY;

-- Profiles: users see only their own
CREATE POLICY "own profile" ON public.profiles
  FOR ALL USING (auth.uid() = id);

-- Sessions: service role only (API routes use service role key)
CREATE POLICY "service role sessions" ON public.sessions
  FOR ALL USING (true);  -- locked down by service role key in API routes

-- Photos: service role only
CREATE POLICY "service role photos" ON public.generated_photos
  FOR ALL USING (true);

CREATE POLICY "service role ref photos" ON public.reference_photos
  FOR ALL USING (true);

-- Reports: anyone can insert, service role reads
CREATE POLICY "insert reports" ON public.reports
  FOR INSERT WITH CHECK (true);
CREATE POLICY "service role reports" ON public.reports
  FOR SELECT USING (true);

-- Device limits: service role only
CREATE POLICY "service role device_limits" ON public.device_limits
  FOR ALL USING (true);

-- ─── STORAGE BUCKETS ──────────────────────────────────────────────────────────
-- Create these in Supabase Dashboard → Storage → New Bucket:
-- Name: reference-photos   | Private | Max file size: 10MB  | Allowed MIME: image/jpeg, image/png
-- Name: generated-photos   | Private | Max file size: 20MB  | Allowed MIME: image/jpeg

-- ─── AUTO CREATE PROFILE ON SIGNUP ────────────────────────────────────────────

CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER AS $$
BEGIN
  INSERT INTO public.profiles (id, email)
  VALUES (NEW.id, NEW.email)
  ON CONFLICT (id) DO NOTHING;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

CREATE TRIGGER on_auth_user_created
  AFTER INSERT ON auth.users
  FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

-- ─── DAILY RESET FUNCTION ─────────────────────────────────────────────────────

CREATE OR REPLACE FUNCTION reset_daily_sessions()
RETURNS void AS $$
BEGIN
  UPDATE public.profiles
  SET sessions_today = 0
  WHERE last_session_date < CURRENT_DATE;
END;
$$ LANGUAGE plpgsql;

-- Done. Now create the two storage buckets manually in the Supabase dashboard.
