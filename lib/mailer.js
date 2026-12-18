/**
 * Sends the "download link" email through Resend's HTTP API when
 * RESEND_API_KEY and MAIL_FROM are set. When they are not, mailConfigured()
 * is false and the screen does not offer the email option at all, so no
 * promise is made that nobody keeps.
 */
export function mailConfigured() {
  return Boolean(process.env.RESEND_API_KEY && process.env.MAIL_FROM)
}

export async function sendDownloadLink({ to, link, expiresAt, fetchImpl = fetch }) {
  if (!mailConfigured()) return { sent: false, reason: 'not_configured' }
  const until = new Date(expiresAt).toUTCString().replace(/ \d\d:\d\d:\d\d GMT$/, '')
  const html = `<div style="font-family:Georgia,serif;background:#09090B;color:#F7F7F5;padding:32px"><h1 style="font-weight:400;font-size:26px;margin:0 0 12px">Your ProfileMuse photos</h1><p style="font-family:Arial,sans-serif;font-size:15px;line-height:1.6;color:#C9C9C4">Here is your private link. It works on any device until ${until}.</p><p><a href="${link}" style="display:inline-block;background:#E2B86B;color:#09090B;padding:14px 22px;border-radius:12px;text-decoration:none;font-family:Arial,sans-serif;font-weight:600">Open my photos</a></p><p style="font-family:Arial,sans-serif;font-size:13px;color:#8A8A85">Your selfies were deleted within 24 hours of upload.</p></div>`
  const res = await fetchImpl('https://api.resend.com/emails', {
    method: 'POST',
    headers: { Authorization: `Bearer ${process.env.RESEND_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({ from: process.env.MAIL_FROM, to: [to], subject: 'Your ProfileMuse photos', html }),
  })
  return { sent: res.ok, reason: res.ok ? null : `http_${res.status}` }
}
