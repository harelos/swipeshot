-- ProfileMuse — Analytics Events Table
-- Run this in Supabase SQL Editor.

CREATE TABLE IF NOT EXISTS public.analytics_events (
  id          UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  event       TEXT NOT NULL,
  user_id     TEXT,
  session_id  UUID,
  ip_address  TEXT,
  user_agent  TEXT,
  meta        JSONB,
  created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analytics_event ON public.analytics_events(event);
CREATE INDEX IF NOT EXISTS idx_analytics_user ON public.analytics_events(user_id);
CREATE INDEX IF NOT EXISTS idx_analytics_created ON public.analytics_events(created_at);

ALTER TABLE public.analytics_events ENABLE ROW LEVEL SECURITY;

-- Service role only (API routes use service role key)
CREATE POLICY "service role analytics" ON public.analytics_events
  FOR ALL USING (true);

-- ─── USEFUL QUERIES (save these for later) ─────────────────────────────────────

-- Funnel conversion (last 7 days):
-- SELECT event, COUNT(*) as count
-- FROM analytics_events
-- WHERE created_at > NOW() - INTERVAL '7 days'
-- GROUP BY event
-- ORDER BY count DESC;

-- Daily unique users per funnel step:
-- SELECT event, DATE(created_at) as day, COUNT(DISTINCT user_id) as unique_users
-- FROM analytics_events
-- WHERE created_at > NOW() - INTERVAL '30 days'
-- GROUP BY event, day
-- ORDER BY day, unique_users DESC;

-- Free-to-paid conversion rate:
-- SELECT
--   (SELECT COUNT(DISTINCT user_id) FROM analytics_events WHERE event = 'payment.complete' AND created_at > NOW() - INTERVAL '7 days')::float /
--   NULLIF((SELECT COUNT(DISTINCT user_id) FROM analytics_events WHERE event = 'results.view' AND created_at > NOW() - INTERVAL '7 days'), 0)
--   AS conversion_rate;
