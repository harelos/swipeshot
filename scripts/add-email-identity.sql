-- ProfileMuse email identity registration migration
-- Run once in the Supabase SQL Editor before deploying the matching application code.
-- This keeps anonymous sessions while giving every submitted email one durable profile.

BEGIN;

-- Profiles are used both by optional Supabase Auth users and by email-only users.
-- Auth-created UUIDs continue to work; email-only profiles receive a database UUID.
ALTER TABLE public.profiles DROP CONSTRAINT IF EXISTS profiles_id_fkey;
ALTER TABLE public.profiles ALTER COLUMN id SET DEFAULT gen_random_uuid();

UPDATE public.profiles
SET email = lower(btrim(email))
WHERE email IS NOT NULL;

DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM public.profiles
    WHERE email IS NOT NULL
    GROUP BY email
    HAVING count(*) > 1
  ) THEN
    RAISE EXCEPTION 'Duplicate profile emails must be resolved before adding the email identity constraint';
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.profiles'::regclass AND conname = 'profiles_email_key'
  ) THEN
    ALTER TABLE public.profiles ADD CONSTRAINT profiles_email_key UNIQUE (email);
  END IF;
END $$;

CREATE OR REPLACE FUNCTION public.register_email_identity(
  p_email TEXT,
  p_session_id UUID,
  p_anonymous_user_id TEXT
)
RETURNS TABLE (profile_id UUID, existing BOOLEAN)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
  v_email TEXT := lower(btrim(p_email));
  v_session_user_id TEXT;
  v_profile_id UUID;
  v_existing BOOLEAN := false;
BEGIN
  IF v_email IS NULL OR v_email !~ '^[^[:space:]@]+@[^[:space:]@]+\.[^[:space:]@]+$' THEN
    RAISE EXCEPTION 'invalid_email' USING ERRCODE = '22023';
  END IF;

  SELECT user_id INTO v_session_user_id
  FROM public.sessions
  WHERE id = p_session_id
  FOR UPDATE;

  IF NOT FOUND THEN
    RAISE EXCEPTION 'session_not_found' USING ERRCODE = 'P0002';
  END IF;

  SELECT id INTO v_profile_id
  FROM public.profiles
  WHERE email = v_email;

  IF FOUND THEN
    v_existing := true;
    IF v_session_user_id <> p_anonymous_user_id AND v_session_user_id <> v_profile_id::TEXT THEN
      RAISE EXCEPTION 'session_already_linked' USING ERRCODE = 'P0001';
    END IF;
  ELSE
    IF v_session_user_id <> p_anonymous_user_id THEN
      RAISE EXCEPTION 'session_already_linked' USING ERRCODE = 'P0001';
    END IF;

    INSERT INTO public.profiles (email, tier)
    VALUES (v_email, 'free')
    ON CONFLICT (email) DO NOTHING
    RETURNING id INTO v_profile_id;

    IF v_profile_id IS NULL THEN
      SELECT id INTO v_profile_id FROM public.profiles WHERE email = v_email;
      v_existing := true;
    END IF;
  END IF;

  UPDATE public.sessions
  SET user_id = v_profile_id::TEXT
  WHERE id = p_session_id;

  RETURN QUERY SELECT v_profile_id, v_existing;
END;
$$;

REVOKE ALL ON FUNCTION public.register_email_identity(TEXT, UUID, TEXT) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.register_email_identity(TEXT, UUID, TEXT) TO service_role;

COMMIT;
