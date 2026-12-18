export default function PrivacyPage() {
  return (
    <main className="max-w-2xl mx-auto px-5 py-12">
      <h1 className="serif text-[40px] leading-tight mb-2">Privacy Policy</h1>
      <p className="text-faint text-sm mb-8">Last updated: 18 December 2026</p>

      <div className="space-y-8 text-sm text-muted leading-relaxed">
        <section>
          <h2 className="text-ink font-semibold text-base mb-2">What we collect</h2>
          <p>ProfileMuse collects the selfies you upload and the three choices you make (who, age vibe, three photo vibes) to generate AI lifestyle photos of you. You do not need an account: the app signs you in anonymously with Firebase so your photos stay yours. To stop abuse of the free preview we keep a one-way hash of your device's browser settings, your IP address and a device cookie, and we may ask Cloudflare Turnstile to confirm you are a person. Email is optional: if you ask us to email your download link, we keep that address to send it. Google Play processes purchases; ProfileMuse stores only what you bought and a hashed purchase reference.</p>
        </section>

        <section>
          <h2 className="text-ink font-semibold text-base mb-2">How we use your photos</h2>
          <p>Your selfies are used only to generate your photos. They are described by OpenAI (to keep your look consistent), checked by Google Cloud Vision for safety, and sent to Replicate&apos;s image-generation service. <strong className="text-ink">Your selfies are deleted within 24 hours of upload</strong>, by a cleanup that runs every hour and keeps a log of each run. Generated photos are kept for 24 hours on a free preview and for 30 days after a pack purchase, then deleted. If you need new photos after your selfies are gone, the app asks you to upload them again.</p>
        </section>

        <section>
          <h2 className="text-ink font-semibold text-base mb-2">We never do these things</h2>
          <ul className="space-y-1 list-disc list-inside">
            <li>We never use your photos to train AI models without your explicit opt-in consent</li>
            <li>We never sell your personal data or photos to third parties</li>
            <li>We never share your photos with advertisers</li>
          </ul>
        </section>

        <section>
          <h2 className="text-ink font-semibold text-base mb-2">Third-party services</h2>
          <p>We use the following third-party services to operate ProfileMuse:</p>
          <ul className="space-y-1 list-disc list-inside mt-2">
            <li>Replicate — for AI image generation</li>
            <li>Google Cloud Vision — for image safety moderation</li>
            <li>OpenAI (GPT) — to describe your look from your selfies and, in larger packs, to write bio and prompt suggestions</li>
            <li>Railway Postgres and private Railway storage — for secure data storage</li>
            <li>Firebase Authentication (Google) — anonymous sign-in</li>
            <li>Cloudflare Turnstile — to tell people from bots on the free preview</li>
            <li>Resend — only if you ask us to email your download link</li>
            <li>Google Play — for Android purchase processing</li>
          </ul>
          <p className="mt-2">Each service has their own privacy policy governing how they handle data.</p>
        </section>

        <section>
          <h2 className="text-ink font-semibold text-base mb-2">Your rights</h2>
          <p>You can <a href="/delete-account" className="text-accent underline">request deletion of all your data</a> at any time. Under GDPR and CCPA, you have the right to access, correct, and delete your personal data.</p>
        </section>

        <section>
          <h2 className="text-ink font-semibold text-base mb-2">Age requirement</h2>
          <p>ProfileMuse is only available to users who are 18 years of age or older. We do not knowingly collect data from minors. If you believe a minor has used our service, please contact us immediately.</p>
        </section>

        <section>
          <h2 className="text-ink font-semibold text-base mb-2">Contact</h2>
          <p>Questions? Email us at support@tigerbrandsglobal.com</p>
        </section>
      </div>

      <div className="mt-8 pt-8 border-t border-border">
        <a href="/child-safety" className="text-accent text-sm hover:underline block mb-3">Published Child Safety Standards</a>
        <a href="/" className="text-accent text-sm hover:underline">← Back to ProfileMuse</a>
      </div>
    </main>
  )
}
