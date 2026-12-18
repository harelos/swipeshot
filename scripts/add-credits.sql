-- ProfileMuse — Credits System Migration
-- Run in Supabase SQL Editor

-- ─── UPDATE PROFILES TABLE ─────────────────────────────────────────────────────

-- Add credits and tier tracking columns
ALTER TABLE public.profiles
  ADD COLUMN IF NOT EXISTS credits_remaining INT DEFAULT 0,
  ADD COLUMN IF NOT EXISTS credits_monthly INT DEFAULT 0,
  ADD COLUMN IF NOT EXISTS credits_used_this_month INT DEFAULT 0,
  ADD COLUMN IF NOT EXISTS credits_reset_date DATE DEFAULT CURRENT_DATE;

-- Update tier CHECK constraint to support new tiers
ALTER TABLE public.profiles DROP CONSTRAINT IF EXISTS profiles_tier_check;
ALTER TABLE public.profiles ADD CONSTRAINT profiles_tier_check
  CHECK (tier IN ('free', 'starter', 'pro', 'personal', 'premium', 'premium_plus'));

-- ─── CREDIT LEDGER (audit trail) ────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS public.credit_ledger (
  id          UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id     TEXT NOT NULL,
  session_id  UUID REFERENCES public.sessions(id) ON DELETE SET NULL,
  amount      INT NOT NULL,  -- negative = deduction, positive = top-up/reset
  reason      TEXT NOT NULL,  -- 'generation', 'revision', 'monthly_reset', 'manual_topup'
  balance     INT NOT NULL,  -- balance AFTER this transaction
  created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_user ON public.credit_ledger(user_id);
CREATE INDEX IF NOT EXISTS idx_credit_ledger_created ON public.credit_ledger(created_at);

ALTER TABLE public.credit_ledger ENABLE ROW LEVEL SECURITY;
CREATE POLICY "service role credit ledger" ON public.credit_ledger FOR ALL USING (true);

-- ─── REVISION TRACKING ─────────────────────────────────────────────────────────

-- Add replicate_url column if missing (for revision source tracking)
ALTER TABLE public.generated_photos
  ADD COLUMN IF NOT EXISTS replicate_url TEXT,
  ADD COLUMN IF NOT EXISTS revision_of UUID REFERENCES public.generated_photos(id),
  ADD COLUMN IF NOT EXISTS revision_number INT DEFAULT 0;

-- ─── TIER CONFIGURATION (reference, not enforced by DB) ────────────────────────

-- This is for documentation. Actual enforcement is in lib/credits.js.
-- 
-- Tier: free
--   Credits/month: 0 (1 free photo via device tracking, no credits needed)
--   Quality: Default (with watermark — show them the potential)
--
-- Tier: starter ($9.99/mo)
--   Credits/month: 10
--   Quality: Turbo (rendering_speed = 'Turbo', $0.10/photo)
--   Features: No watermark, no bios, self-serve
--
-- Tier: pro ($29.99/mo)
--   Credits/month: 50
--   Quality: Default (rendering_speed = 'Default', $0.15/photo)  
--   Features: No watermark, AI bios, email support, revisions
--
-- Tier: personal ($199/mo)
--   Credits/month: 100
--   Quality: Quality (rendering_speed = 'Quality', $0.20/photo)
--   Features: No watermark, AI bios, live chat, personal stylist,
--             marketed as "unlimited" (TOS: up to 100 generations)

-- ─── USEFUL QUERIES ────────────────────────────────────────────────────────────

-- Check a user's credit balance:
-- SELECT credits_remaining, credits_used_this_month, credits_monthly, tier
-- FROM profiles WHERE id = 'USER_ID';

-- Monthly credit usage by tier:
-- SELECT tier, AVG(credits_used_this_month) as avg_usage, COUNT(*) as users
-- FROM profiles WHERE tier != 'free' GROUP BY tier;

-- Revenue by tier:
-- SELECT tier, COUNT(*) as subscribers,
--   CASE tier 
--     WHEN 'starter' THEN COUNT(*) * 9.99
--     WHEN 'pro' THEN COUNT(*) * 29.99
--     WHEN 'personal' THEN COUNT(*) * 199.00
--   END as monthly_revenue
-- FROM profiles WHERE tier IN ('starter', 'pro', 'personal') GROUP BY tier;
