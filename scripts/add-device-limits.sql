-- ProfileMuse — Add device_limits table (anti-abuse)
-- Run this in Supabase SQL Editor if you already have the other tables.

CREATE TABLE IF NOT EXISTS public.device_limits (
  id                      UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  device_id               TEXT UNIQUE NOT NULL,
  ip_address              TEXT,
  free_generations_today   INT DEFAULT 0,
  total_generations        INT DEFAULT 0,
  last_generation_date     DATE,
  blocked                  BOOLEAN DEFAULT false,
  created_at              TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_device_limits_device_id ON public.device_limits(device_id);
CREATE INDEX IF NOT EXISTS idx_device_limits_ip ON public.device_limits(ip_address);

ALTER TABLE public.device_limits ENABLE ROW LEVEL SECURITY;

CREATE POLICY "service role device_limits" ON public.device_limits
  FOR ALL USING (true);
