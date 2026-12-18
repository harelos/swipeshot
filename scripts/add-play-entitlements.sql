-- ProfileMuse Google Play Billing entitlement migration.
-- Run after seed-db.sql, add-credits.sql, and add-email-identity.sql.

BEGIN;

ALTER TABLE public.profiles
  ADD COLUMN IF NOT EXISTS is_paid BOOLEAN NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS billing_source TEXT,
  ADD COLUMN IF NOT EXISTS entitlement_status TEXT NOT NULL DEFAULT 'free',
  ADD COLUMN IF NOT EXISTS entitlement_updated_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS public.play_entitlements (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  profile_id UUID NOT NULL REFERENCES public.profiles(id) ON DELETE CASCADE,
  source TEXT NOT NULL DEFAULT 'google_play' CHECK (source = 'google_play'),
  product_id TEXT NOT NULL,
  product_type TEXT NOT NULL CHECK (product_type IN ('subs', 'inapp')),
  tier TEXT NOT NULL CHECK (tier IN ('starter', 'pro', 'personal')),
  purchase_token_hash TEXT NOT NULL UNIQUE,
  order_id_hash TEXT,
  status TEXT NOT NULL CHECK (status IN ('active', 'pending', 'cancelled', 'expired', 'revoked')),
  is_paid BOOLEAN NOT NULL DEFAULT false,
  expires_at TIMESTAMPTZ,
  last_verified_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_play_entitlements_profile_status
  ON public.play_entitlements(profile_id, status);
CREATE INDEX IF NOT EXISTS idx_play_entitlements_expiry
  ON public.play_entitlements(expires_at)
  WHERE expires_at IS NOT NULL;

ALTER TABLE public.play_entitlements ENABLE ROW LEVEL SECURITY;
CREATE POLICY "service role play entitlements" ON public.play_entitlements FOR ALL USING (true);

COMMIT;
