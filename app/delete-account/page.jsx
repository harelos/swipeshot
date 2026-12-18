export const metadata = {
  title: 'Delete your ProfileMuse data',
  description: 'How to request deletion of your ProfileMuse account and data.',
}

export default function DeleteAccountPage() {
  return (
    <main className="mx-auto max-w-2xl px-5 py-12 text-slate-100">
      <h1 className="mb-5 text-3xl font-bold">Delete your ProfileMuse data</h1>
      <p className="mb-5 text-slate-300">You can ask us to delete your ProfileMuse data at any time.</p>
      <ol className="mb-6 list-decimal space-y-3 pl-5 text-slate-300">
        <li>Email <a className="text-pink-300 underline" href="mailto:support@tigerbrandsglobal.com?subject=ProfileMuse%20data%20deletion%20request">support@tigerbrandsglobal.com</a> from the email address you used in ProfileMuse.</li>
        <li>Use the subject line “ProfileMuse data deletion request”.</li>
        <li>We will confirm the request and delete your account information, uploaded reference photos, generated photo files, session data, reports, and active entitlement records associated with that email.</li>
      </ol>
      <p className="text-sm text-slate-400">We may retain the minimum information required to meet legal, fraud-prevention, or Google Play purchase-record obligations. We will tell you if that applies to your request.</p>
    </main>
  )
}
