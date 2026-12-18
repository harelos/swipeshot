import { mailConfigured } from '@/lib/mailer'

export const dynamic = 'force-dynamic'

/** Public switches the screens need. No secrets. */
export async function GET() {
  return Response.json({
    emailLink: mailConfigured(),
    turnstileSiteKey: process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY || null,
  })
}
