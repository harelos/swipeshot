export const metadata = {
  title: 'ProfileMuse: AI Dating Photos Child Safety Standards',
  description: 'Published child safety standards for ProfileMuse: AI Dating Photos.',
}

export default function ChildSafetyPage() {
  return (
    <main className="max-w-3xl mx-auto px-5 py-12">
      <div className="mb-10">
        <p className="text-xs font-semibold uppercase tracking-wider text-accent mb-3">ProfileMuse: AI Dating Photos</p>
        <h1 className="text-3xl font-bold mb-3">Child Safety Standards</h1>
        <p className="text-muted text-sm">Last updated: August 20, 2026</p>
      </div>

      <div className="space-y-8 text-sm text-muted leading-relaxed">
        <section>
          <h2 className="text-white font-semibold text-base mb-2">Our commitment</h2>
          <p>ProfileMuse: AI Dating Photos is an adult-only creative photo service from TigerBrands Global. We have zero tolerance for child sexual abuse and exploitation (CSAE) and child sexual abuse material (CSAM). ProfileMuse: AI Dating Photos must never be used to create, upload, request, store, distribute, or promote content that sexually exploits, abuses, endangers, or depicts a minor in a sexual context.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Age and prohibited content</h2>
          <ul className="space-y-2 list-disc list-inside">
            <li>ProfileMuse is only for people who are 18 years of age or older.</li>
            <li>Users may not upload or generate images of minors or use the service to sexualize, groom, exploit, threaten, or endanger a child.</li>
            <li>Users may not upload another person&apos;s photo without that person&apos;s consent, create deepfakes, or create content intended to harass, defame, or harm someone.</li>
            <li>Any attempt to create or distribute CSAE or CSAM is prohibited and may result in immediate blocking, removal, account termination, and reporting to the appropriate authorities where required or appropriate.</li>
          </ul>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Reporting inside ProfileMuse</h2>
          <p>Users can report a generated image from the in-app report control shown on the image screen. Reports are recorded for moderation review. If you cannot access the app, you can report a child-safety concern directly by email using the contact details below. Include enough information for us to locate the content, but do not send illegal imagery by email.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">How we respond</h2>
          <p>ProfileMuse uses image-safety moderation on submitted and generated images and maintains a moderation queue for user reports. When we obtain actual knowledge of CSAE or CSAM, we will take appropriate action under these standards and applicable law. This may include restricting access, removing content, preserving relevant information when lawful and necessary, terminating accounts, and reporting to the appropriate child-safety or law-enforcement authority.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Child safety point of contact</h2>
          <p>The TigerBrands Global Child Safety Contact Team is available to receive child-safety reports and requests from Google Play. Contact us at{' '}<a className="text-accent underline" href="mailto:support@tigerbrandsglobal.com?subject=ProfileMuse%20child%20safety%20report">support@tigerbrandsglobal.com</a>{' '}with the subject line “ProfileMuse child safety report”. We aim to review safety reports promptly and take action consistent with these standards and applicable law.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Related policies</h2>
          <p>These standards supplement the{' '}<a className="text-accent underline" href="/terms">ProfileMuse Terms of Service</a>{' '}and{' '}<a className="text-accent underline" href="/privacy">ProfileMuse Privacy Policy</a>.</p>
        </section>
      </div>

      <div className="mt-10 pt-8 border-t border-border">
        <a href="/" className="text-accent text-sm hover:underline">Back to ProfileMuse</a>
      </div>
    </main>
  )
}
