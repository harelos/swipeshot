# SwipeShot 📸

> AI-generated lifestyle photos for your dating profile. Built around your real face, your real life.

---

## Quick Start

```bash
chmod +x scripts/setup.sh && ./scripts/setup.sh
```

Then fill in `.env.local` with your API keys (see below), run the SQL schema, and start:

```bash
npm run dev
```

---

## API Keys — Step by Step

### 1. Gemini (Google) — for image generation
1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Click **Get API Key → Create API key**
3. Copy → paste as `GEMINI_API_KEY` in `.env.local`

### 2. Google Cloud Vision — for content safety
1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. APIs & Services → Enable **Cloud Vision API**
3. Credentials → Create Credentials → API Key
4. Restrict key to Cloud Vision API only
5. Copy → paste as `GOOGLE_CLOUD_VISION_API_KEY`

### 3. Perspective API — for text moderation
1. Go to [perspectiveapi.com](https://perspectiveapi.com) → Get Started
2. Apply (takes 1–2 days to approve)
3. While waiting: set `PERSPECTIVE_API_KEY=MOCK` in `.env.local`
   The app runs in mock mode (auto-passes all text moderation) until approved.

### 4. Anthropic (Claude) — for Pixel chat + face analysis
1. Go to [console.anthropic.com](https://console.anthropic.com) → API Keys → Create Key
2. Copy → paste as `ANTHROPIC_API_KEY`

### 5. Supabase — database + storage
1. Go to [supabase.com](https://supabase.com) → New Project → name it "swipeshot"
2. Settings → API:
   - Project URL → `NEXT_PUBLIC_SUPABASE_URL`
   - anon public key → `NEXT_PUBLIC_SUPABASE_ANON_KEY`
   - service_role key → `SUPABASE_SERVICE_ROLE_KEY`
3. SQL Editor → paste and run `scripts/seed-db.sql`
4. Storage → New Bucket:
   - Name: `reference-photos` | Private | Max size: 10MB
   - Name: `generated-photos` | Private | Max size: 20MB

### 6. Stripe — payments
1. Go to [stripe.com](https://stripe.com) → Dashboard
2. Developers → API Keys:
   - Secret key → `STRIPE_SECRET_KEY`
   - Publishable key → `NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY`
3. Products → Create 3 products:
   - "SwipeShot One-Time" → $5.99 one-time → copy Price ID → `STRIPE_PRICE_ONETIME`
   - "SwipeShot Premium" → $9.99/month → copy Price ID → `STRIPE_PRICE_MONTHLY`
   - "SwipeShot Premium+" → $19.99/month → copy Price ID → `STRIPE_PRICE_PREMIUM_PLUS`
4. Webhooks → Add endpoint: `https://yourapp.vercel.app/api/stripe/webhook`
   - Events: `checkout.session.completed`, `customer.subscription.deleted`
   - Copy Signing Secret → `STRIPE_WEBHOOK_SECRET`

**Local webhook testing:**
```bash
brew install stripe/stripe-cli/stripe
stripe login
stripe listen --forward-to localhost:3000/api/stripe/webhook
```

---

## Deploy to Vercel

```bash
npm install -g vercel
vercel login
vercel

# Add all env vars
vercel env add GEMINI_API_KEY
vercel env add GOOGLE_CLOUD_VISION_API_KEY
vercel env add PERSPECTIVE_API_KEY
vercel env add ANTHROPIC_API_KEY
vercel env add NEXT_PUBLIC_SUPABASE_URL
vercel env add NEXT_PUBLIC_SUPABASE_ANON_KEY
vercel env add SUPABASE_SERVICE_ROLE_KEY
vercel env add STRIPE_SECRET_KEY
vercel env add NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY
vercel env add STRIPE_WEBHOOK_SECRET
vercel env add STRIPE_PRICE_ONETIME
vercel env add STRIPE_PRICE_MONTHLY
vercel env add STRIPE_PRICE_PREMIUM_PLUS
vercel env add NEXT_PUBLIC_APP_URL
vercel env add CRON_SECRET

vercel --prod
```

After deploying, update your Stripe webhook URL to the production domain.

---

## Testing Checklist

### Compliance gates
- [ ] Age gate appears on first visit, cannot be skipped
- [ ] Watermark disclosure modal appears for free users before generation
- [ ] AI badge visible on every generated photo
- [ ] Report button present on every generated photo

### Flow
- [ ] Upload 3+ photos → extraction succeeds
- [ ] Pixel chat completes and produces valid JSON profile
- [ ] Free tier generates exactly 3 photos
- [ ] Locked cards appear after 3 free photos
- [ ] Stripe test payment succeeds (card: 4242 4242 4242 4242)
- [ ] Premium generates 12 photos without watermark

### Stripe test cards
- ✅ Success: `4242 4242 4242 4242`
- ❌ Decline: `4000 0000 0000 0002`
- 🔐 3DS: `4000 0025 0000 3155`

---

## Project Structure

```
swipeshot/
├── app/                    Next.js App Router pages
│   ├── page.jsx            Landing page
│   ├── onboard/upload/     Step 1: Photo upload
│   ├── onboard/chat/       Step 2: Pixel questionnaire
│   ├── onboard/preview/    Step 3: Review + generate
│   ├── generate/           Generation screen (calls API, shows loader)
│   ├── results/            Photo results + upsell
│   ├── upgrade/            Pricing page
│   ├── privacy/            Privacy policy
│   ├── terms/              Terms of service
│   ├── admin/              Moderation queue (password protected)
│   └── api/                All API routes (server-side only)
├── components/             React UI components
├── lib/                    Prompt building system + DB clients
├── store/                  Zustand session state
└── scripts/                Setup + SQL schema
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Face not consistent | Check reference photos are being passed to Imagen API — log `referenceImages` array |
| `personGeneration not supported` | Ensure model is `imagen-3.0-generate-002` not flash |
| Stripe webhook 400 | Re-copy signing secret from Stripe dashboard post-deploy |
| Supabase RLS blocking | API routes use `SUPABASE_SERVICE_ROLE_KEY` not anon key |
| Images blank / blocked | SafeSearch too aggressive — check Vision API response |
| Generation >60s | Imagen API busy — timeout is set to 90s, normal during peak |
| Perspective `MOCK` errors | Expected until real key approved — mock mode passes everything |

---

*SwipeShot — Built for people who deserve better photos.*
