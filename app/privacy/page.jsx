export default function PrivacyPage() {
  return (
    <main className="max-w-2xl mx-auto px-5 py-12">
      <h1 className="text-2xl font-bold mb-2">Privacy Policy</h1>
      <p className="text-muted text-sm mb-8">Last updated: January 2025</p>

      <div className="space-y-8 text-sm text-muted leading-relaxed">
        <section>
          <h2 className="text-white font-semibold text-base mb-2">What we collect</h2>
          <p>SwipeShot collects the photos you upload for the purpose of generating AI lifestyle photos. We also collect basic account information (email address) if you create an account, and payment information processed securely through Stripe.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">How we use your photos</h2>
          <p>Your uploaded photos are used exclusively to generate your AI lifestyle photos. They are processed by Google&apos;s Imagen 3 model and analyzed by OpenAI for facial feature extraction. Your photos are stored securely and <strong className="text-white">automatically deleted after 24 hours</strong>.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">We never do these things</h2>
          <ul className="space-y-1 list-disc list-inside">
            <li>We never use your photos to train AI models without your explicit opt-in consent</li>
            <li>We never sell your personal data or photos to third parties</li>
            <li>We never share your photos with advertisers</li>
            <li>We never retain your photos after 24 hours</li>
          </ul>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Third-party services</h2>
          <p>We use the following third-party services to operate SwipeShot:</p>
          <ul className="space-y-1 list-disc list-inside mt-2">
            <li>Google Gemini API — for AI image generation</li>
            <li>Google Cloud Vision — for content safety moderation</li>
            <li>OpenAI (GPT) — for facial analysis and conversational AI</li>
            <li>Supabase — for secure data storage</li>
            <li>Stripe — for payment processing</li>
          </ul>
          <p className="mt-2">Each service has their own privacy policy governing how they handle data.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Your rights</h2>
          <p>You can request deletion of all your data at any time by emailing us. You can also delete your account from within the app, which removes all associated data immediately. Under GDPR and CCPA, you have the right to access, correct, and delete your personal data.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Age requirement</h2>
          <p>SwipeShot is only available to users who are 18 years of age or older. We do not knowingly collect data from minors. If you believe a minor has used our service, please contact us immediately.</p>
        </section>

        <section>
          <h2 className="text-white font-semibold text-base mb-2">Contact</h2>
          <p>Questions? Email us at privacy@swipeshot.app</p>
        </section>
      </div>

      <div className="mt-8 pt-8 border-t border-border">
        <a href="/" className="text-accent text-sm hover:underline">← Back to SwipeShot</a>
      </div>
    </main>
  )
}
