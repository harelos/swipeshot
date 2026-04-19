# SwipeShot — Complete Deployment Guide
## From your laptop to a live Android app on Google Play

---

## ⚡ The 10 Things You Do Manually (everything else is automated)

| # | What | Where | Time |
|---|---|---|---|
| 1 | Create Replicate account + API token | replicate.com | 3 min |
| 2 | Create Anthropic account + API key | console.anthropic.com | 3 min |
| 3 | Create Supabase project | supabase.com | 5 min |
| 4 | Run SQL schema in Supabase | SQL Editor (paste 1 file) | 2 min |
| 5 | Create 2 storage buckets in Supabase | Storage dashboard | 2 min |
| 6 | Create Stripe account + 3 products | stripe.com | 10 min |
| 7 | Create Vercel account + deploy | vercel.com | 5 min |
| 8 | Enable Google Cloud Vision (optional) | console.cloud.google.com | 3 min |
| 9 | Fill in .env.local | Your text editor | 5 min |
| 10 | Install Android Studio + build APK | androidstudio.google.com | 20 min |

**Total: ~1 hour**

---

## PART 1 — LOCAL SETUP

### Step 1.1 — Install prerequisites

You need Node.js 18+ and Git. Check:
```bash
node --version   # should be 18+
git --version    # any version fine
```

If you don't have them:
- Node.js: https://nodejs.org (download LTS)
- Git: https://git-scm.com/downloads

### Step 1.2 — Get the code on your machine

```bash
# Option A: Clone from GitHub (after you push it there — see Part 4)
git clone https://github.com/YOUR_USERNAME/swipeshot.git
cd swipeshot

# Option B: If you have the folder already
cd swipeshot
```

### Step 1.3 — Run the setup script

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh
```

This installs all dependencies and creates `.env.local` from the template.

### Step 1.4 — Fill in .env.local

Open `.env.local` in any text editor. You need to fill in each value.
Follow the API Keys section below for where to get each one.

---

## PART 2 — API KEYS (get these one by one)

### 2.1 — Replicate (REQUIRED — this is your image generator)

Replicate runs InstantID + SDXL. This is what generates the photos.
**Why Replicate instead of Imagen 3?**
InstantID is specifically built for face-consistent generation. It extracts
a facial identity embedding from your reference photos and locks it into
every single generated image. Results are dramatically more consistent.

1. Go to **replicate.com**
2. Sign up (free — pay per generation)
3. Click your avatar → **API tokens** → **Create token**
4. Copy the token (starts with `r8_`)
5. Paste into `.env.local` as `REPLICATE_API_TOKEN=r8_xxxxx`

**Cost:**
- InstantID SDXL = ~$0.023 per image
- Free tier: no free credits, but very cheap
- 3 free photos = ~$0.07 | 12 premium photos = ~$0.28

### 2.2 — Anthropic (REQUIRED — Pixel chat + face analysis)

1. Go to **console.anthropic.com**
2. Sign up
3. API Keys → **Create Key** → name it "swipeshot"
4. Copy and paste as `ANTHROPIC_API_KEY=sk-ant-xxxxx`

**Cost:** ~$0.003 per full Pixel conversation (extremely cheap)

### 2.3 — Supabase (REQUIRED — database + photo storage)

1. Go to **supabase.com** → **New Project**
2. Name: `swipeshot` | Choose your region | Set a database password
3. Wait ~2 minutes for it to initialize
4. Go to **Project Settings → API**:
   - "Project URL" → paste as `NEXT_PUBLIC_SUPABASE_URL`
   - "anon public" → paste as `NEXT_PUBLIC_SUPABASE_ANON_KEY`
   - "service_role secret" → paste as `SUPABASE_SERVICE_ROLE_KEY`

**Run the database schema:**
5. Go to **SQL Editor** in your Supabase project
6. Click **New Query**
7. Open `scripts/seed-db.sql` from this project
8. Copy the entire contents → paste into SQL Editor → click **Run**
9. You should see "Success" — all tables created

**Create storage buckets:**
10. Go to **Storage** in your Supabase project
11. Click **New Bucket**:
    - Name: `reference-photos` | Toggle **Private** ON | Max file size: 10MB
12. Click **New Bucket** again:
    - Name: `generated-photos` | Toggle **Private** ON | Max file size: 20MB

**Cost:** Free tier (500MB storage, 2GB bandwidth/month) — plenty to start

### 2.4 — Stripe (REQUIRED — payments)

1. Go to **stripe.com** → Create account
2. Complete verification (takes a few minutes)
3. Go to **Developers → API Keys**:
   - "Publishable key" → paste as `NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY`
   - "Secret key" → paste as `STRIPE_SECRET_KEY`

**Create products:**
4. Go to **Products → Add Product**

   **Product 1:**
   - Name: `SwipeShot One-Time`
   - Price: `$5.99` | One time
   - Click **Save product** → copy the Price ID (starts with `price_`)
   - Paste as `NEXT_PUBLIC_STRIPE_PRICE_ONETIME=price_xxxxx`

   **Product 2:**
   - Name: `SwipeShot Premium`
   - Price: `$9.99` | Recurring | Monthly
   - Save → copy Price ID → `NEXT_PUBLIC_STRIPE_PRICE_MONTHLY=price_xxxxx`

   **Product 3:**
   - Name: `SwipeShot Premium+`
   - Price: `$19.99` | Recurring | Monthly
   - Save → copy Price ID → `NEXT_PUBLIC_STRIPE_PRICE_PLUS=price_xxxxx`

**Webhook (do this AFTER deploying to Vercel in Part 3):**
5. Developers → Webhooks → **Add endpoint**
6. URL: `https://YOUR-APP.vercel.app/api/stripe/webhook`
7. Events to listen for: `checkout.session.completed`, `customer.subscription.deleted`
8. **Add endpoint** → copy "Signing secret" → paste as `STRIPE_WEBHOOK_SECRET`

### 2.5 — Google Cloud Vision (optional but recommended — content safety)

1. Go to **console.cloud.google.com**
2. Create a project or use existing
3. **APIs & Services → Library** → search "Cloud Vision API" → Enable
4. **APIs & Services → Credentials → Create Credentials → API Key**
5. Click **Restrict Key** → API restrictions → Cloud Vision API only
6. Copy key → paste as `GOOGLE_CLOUD_VISION_API_KEY`

If you skip this: set `GOOGLE_CLOUD_VISION_API_KEY=SKIP` in `.env.local`
The SafeSearch check will be bypassed (not recommended for production).

### 2.6 — Redis / Upstash (optional — recommended for >10 users/day)

Without Redis, generation runs inline (works fine for low traffic).
With Redis, jobs queue properly and heavy traffic won't crash the server.

1. Go to **upstash.com** → **Create Database**
2. Name: `swipeshot-queue` | Region: closest to your Vercel region
3. Click the database → **REST API** tab → copy **UPSTASH_REDIS_REST_URL**
4. But we need the raw Redis URL: go to **Details** tab → copy `Redis URL`
5. Paste as `REDIS_URL=redis://default:PASSWORD@HOSTNAME:PORT`

If you skip this: leave `REDIS_URL=MOCK` in `.env.local`

---

## PART 3 — DEPLOY TO VERCEL

Vercel hosts the web app. Free tier works fine to start.

### Step 3.1 — Push to GitHub first

```bash
# One-time: create a GitHub account at github.com if you don't have one

# Initialize git in your project
git init
git add .
git commit -m "Initial SwipeShot commit"

# Create a new repo on GitHub:
# 1. Go to github.com → click "+" → New repository
# 2. Name: swipeshot | Private | No README
# 3. Copy the repo URL (e.g. https://github.com/yourname/swipeshot.git)

# Connect and push
git remote add origin https://github.com/YOUR_USERNAME/swipeshot.git
git branch -M main
git push -u origin main
```

### Step 3.2 — Connect to Vercel

1. Go to **vercel.com** → Sign up with GitHub
2. Click **Add New → Project**
3. Select your `swipeshot` repository
4. Framework Preset: **Next.js** (auto-detected)
5. Click **Deploy** — it will fail (no env vars yet) — that's fine

### Step 3.3 — Add environment variables

1. In Vercel → your project → **Settings → Environment Variables**
2. Add each variable from your `.env.local` one by one

OR use the Vercel CLI (faster):
```bash
npm install -g vercel
vercel login

# Add all vars at once (you'll be prompted for each value)
vercel env add REPLICATE_API_TOKEN
vercel env add ANTHROPIC_API_KEY
vercel env add NEXT_PUBLIC_SUPABASE_URL
vercel env add NEXT_PUBLIC_SUPABASE_ANON_KEY
vercel env add SUPABASE_SERVICE_ROLE_KEY
vercel env add STRIPE_SECRET_KEY
vercel env add NEXT_PUBLIC_STRIPE_PUBLISHABLE_KEY
vercel env add STRIPE_WEBHOOK_SECRET
vercel env add NEXT_PUBLIC_STRIPE_PRICE_ONETIME
vercel env add NEXT_PUBLIC_STRIPE_PRICE_MONTHLY
vercel env add NEXT_PUBLIC_STRIPE_PRICE_PLUS
vercel env add GOOGLE_CLOUD_VISION_API_KEY
vercel env add REDIS_URL
vercel env add NEXT_PUBLIC_APP_URL
vercel env add CRON_SECRET
vercel env add NEXT_PUBLIC_ADMIN_PASSWORD
```

### Step 3.4 — Redeploy

```bash
vercel --prod
```

Or in the Vercel dashboard: **Deployments → Redeploy latest**

### Step 3.5 — Update NEXT_PUBLIC_APP_URL

In Vercel env vars, update `NEXT_PUBLIC_APP_URL` to your actual domain:
`https://swipeshot.vercel.app` (or your custom domain)

Then redeploy.

### Step 3.6 — Add Stripe webhook

Go back to Stripe → Webhooks → add your production URL:
`https://YOUR-APP.vercel.app/api/stripe/webhook`

### Step 3.7 — Test the live app

Open your Vercel URL and run through:
1. Age gate appears ✓
2. Upload 3 photos → extraction works ✓
3. Pixel chat completes ✓
4. Watermark disclosure appears ✓
5. Generation starts and completes ✓
6. Stripe checkout opens with test card: `4242 4242 4242 4242` ✓

---

## PART 4 — BUILD THE ANDROID APP

SwipeShot is a web app. To put it on Google Play, we wrap it in a native Android container using **Capacitor** (by Ionic). This gives you a real Android app that opens your web app but feels native.

### Step 4.1 — Install Android Studio

1. Download: **https://developer.android.com/studio**
2. Run installer — click Next through everything
3. On first launch: install the Android SDK when prompted
4. This takes 10-20 minutes

### Step 4.2 — Install Capacitor and wrap the app

```bash
# In your swipeshot project folder:
npm install @capacitor/core @capacitor/android @capacitor/cli @capacitor/app

# Initialize Capacitor
npx cap init "SwipeShot" "com.swipeshot.app" --web-dir=out

# Build Next.js as static export
# First, add this to next.config.js:
echo "output: 'export'" >> /tmp/note.txt
# (See next.config.js section below for exact change)

npm run build

# Add Android platform
npx cap add android

# Sync web assets to Android
npx cap sync android
```

### Step 4.3 — Update next.config.js for static export

Replace the contents of `next.config.js` with:
```javascript
/** @type {import('next').NextConfig} */
const nextConfig = {
  // For Vercel (web): comment out the line below
  // For Android build: uncomment the line below
  // output: 'export',
  images: {
    remotePatterns: [{ protocol: 'https', hostname: '*.supabase.co' }],
    unoptimized: true, // Required for static export
  },
}
module.exports = nextConfig
```

For Android builds: uncomment `output: 'export'`
For Vercel web: keep it commented

### Step 4.4 — Configure the Android app

Open Android Studio:
```bash
npx cap open android
```

In Android Studio:

**1. Set target SDK:**
Open `android/app/build.gradle` → find these lines and update:
```gradle
compileSdkVersion 35
targetSdkVersion 35
minSdkVersion 26    // Android 8.0+
```

**2. Add internet permission:**
Open `android/app/src/main/AndroidManifest.xml`
Inside `<manifest>` before `<application>`:
```xml
<uses-permission android:name="android.permission.INTERNET" />
<uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />
```
Note: Do NOT add READ_MEDIA_IMAGES — we use the system photo picker

**3. Configure the WebView URL:**
Open `android/app/src/main/assets/capacitor.config.json`:
```json
{
  "appId": "com.swipeshot.app",
  "appName": "SwipeShot",
  "webDir": "out",
  "server": {
    "url": "https://YOUR-APP.vercel.app",
    "cleartext": false
  }
}
```
This points the Android app to your live Vercel deployment.

**4. Add app icon:**
- In Android Studio: right-click `app/src/main/res` → New → Image Asset
- Icon type: Launcher Icons
- Upload your SwipeShot logo (1024x1024 PNG)
- Click Next → Finish

### Step 4.5 — Build the APK/AAB

**For testing (APK):**
In Android Studio: Build → Build APK
Find the APK at: `android/app/build/outputs/apk/debug/app-debug.apk`

**For Google Play (AAB — required):**
1. Build → Generate Signed Bundle/APK
2. Choose **Android App Bundle**
3. Click **Create new** key store:
   - Save to: `android/keystore.jks` (BACK THIS UP — you can never change it)
   - Key store password: create a strong password
   - Key alias: `swipeshot`
   - Key password: create another strong password
   - Fill in Certificate fields (name, organization, country)
4. Click Next → Release → Finish
5. Find the AAB at: `android/app/build/outputs/bundle/release/app-release.aab`

⚠️ IMPORTANT: Save your keystore file and passwords somewhere safe.
If you lose them, you can NEVER update your app on Google Play.

---

## PART 5 — SUBMIT TO GOOGLE PLAY

### Step 5.1 — Create developer account

1. Go to **play.google.com/console**
2. Sign in with your Google account
3. Pay the one-time registration fee ($25 USD)
4. Complete identity verification (takes a few hours to approve)

### Step 5.2 — Create the app

1. **Create app** → App name: `SwipeShot`
2. Default language: English
3. App type: App (not Game)
4. Free or paid: Free (you handle payments yourself via Stripe)
5. Click Create

### Step 5.3 — Fill in App Content

Go to **Policy → App Content** and complete each section:

**Privacy Policy:**
- URL: `https://YOUR-APP.vercel.app/privacy`

**Ads:**
- Does your app contain ads? **No**

**App Access:**
- All functionality is available without special access

**Content Rating:**
- Launch questionnaire → Category: **Social** or **Lifestyle**
- Questions about user-generated content: **Yes** (photos)
- Questions about sexual content: **No** (we block it)
- Complete → you'll get a rating (likely Everyone or Teen)

**Target Audience:**
- Age groups: **18 and over** ← CRITICAL
- This unlocks the adult dating category

**Data Safety:**
- Data collected: Photos/videos, Personal info (name/email), App activity
- Data shared with third parties: Yes (describe: Anthropic for AI processing, Google for safety)
- Data encrypted in transit: Yes
- User can request deletion: Yes (via support email)
- Data retained: Photos deleted within 24 hours

### Step 5.4 — Store listing

Go to **Main store listing**:

**App name:** SwipeShot — Dating Profile Photos

**Short description (80 chars):**
AI photos that look real. Built around your face, your life.

**Full description (4000 chars):**
```
SwipeShot creates hyper-realistic lifestyle photos for your dating profile using AI.

Not generic AI art — photos built around YOUR face and YOUR actual life.

HOW IT WORKS:
• Upload 3-6 selfies
• Tell Pixel (our AI coach) about your hobbies, travel, and vibe
• Get professional-quality lifestyle photos in minutes

WHAT MAKES IT DIFFERENT:
SwipeShot uses InstantID technology to lock in your facial identity across every generated photo. The result looks like a real photographer followed you around for a day — not an AI that guessed what you might look like.

WHAT YOU GET:
• Free: 3 photos to try it out
• Premium: 12 photos, multiple scenes, no watermark
• Premium+: 30 photos, profile audit, story sequences

SCENES INCLUDE:
Coffee shops, hiking trails, city streets, restaurants, active sports, travel destinations, and more — all matched to your hobbies and lifestyle.

PRIVACY:
Your photos are used only to generate your AI photos and are automatically deleted within 24 hours. We never use your photos for AI training. We never sell your data.

All AI-generated photos are clearly labeled with an AI badge.

For adults 18+ only.
```

**Screenshots:**
- Take screenshots from your live Vercel app on your phone
- You need at least 2 screenshots (recommended: 4-8)
- Size: 1080x1920px for phones
- Show: landing page, upload screen, chat, results

**App icon:** 512x512 PNG (your SwipeShot logo)

**Feature graphic:** 1024x500 PNG (banner image for Play Store)

### Step 5.5 — Upload the AAB

Go to **Release → Production → Create new release**:
1. Upload your `app-release.aab` file
2. Release name: `1.0.0`
3. Release notes: `First release of SwipeShot`
4. Review → Start rollout to Production

### Step 5.6 — Wait for review

Google Play review takes **3-7 days** for new apps in the dating/social category.

Common rejection reasons and fixes:
- **Missing privacy policy URL**: add it to App Content section
- **Age gate not working**: test that the checkbox actually blocks access
- **AI content not disclosed**: make sure "AI" badge is visible on every photo
- **Permissions too broad**: ensure no READ_MEDIA_IMAGES in manifest

If rejected, fix the issue and resubmit. You can resubmit as many times as needed.

---

## PART 6 — SCALING (when you have paying users)

### When to switch from Replicate to RunPod

Switch when your monthly Replicate bill exceeds ~$200-300.
RunPod costs ~60% less at volume.

**RunPod setup:**
1. Go to **runpod.io** → Create account
2. **Serverless → New Endpoint**
3. Template: search "InstantID" → select the official template
4. Min workers: 0 (scale to zero when idle)
5. Max workers: 3-5 depending on expected traffic
6. Click **Deploy**
7. Copy your Endpoint ID

**In `.env.local`:**
```
RUNPOD_API_KEY=your_key
RUNPOD_ENDPOINT_ID=your_endpoint_id
```

**In `lib/replicateClient.js`:**
Scroll to the bottom — there's a commented RunPod implementation.
Uncomment it and comment out the Replicate section.

### Add Redis for production queue

If you skipped Upstash Redis earlier, add it now:
1. **upstash.com** → Create Redis database
2. Copy the Redis URL
3. Update `REDIS_URL` in Vercel env vars
4. Redeploy

---

## PART 7 — QUICK REFERENCE

### Run locally
```bash
npm run dev
# Open http://localhost:3000
```

### Deploy update to Vercel
```bash
git add .
git commit -m "Your change description"
git push origin main
# Vercel auto-deploys on push
```

### Update Android app
```bash
npm run build          # Rebuild static export
npx cap sync android   # Sync to Android project
# Then rebuild AAB in Android Studio and upload to Play Console
```

### Test Stripe payments locally
```bash
# Install Stripe CLI: https://stripe.com/docs/stripe-cli
stripe login
stripe listen --forward-to localhost:3000/api/stripe/webhook
# Use test card: 4242 4242 4242 4242 | any future date | any CVV
```

### View moderation queue
```
https://YOUR-APP.vercel.app/admin
Password: whatever you set as NEXT_PUBLIC_ADMIN_PASSWORD
```

### Check generation logs
```
Vercel Dashboard → your project → Functions → /api/generate
```

---

## PART 8 — TROUBLESHOOTING

| Problem | Fix |
|---|---|
| Replicate returns 401 | Check REPLICATE_API_TOKEN starts with `r8_` and is correct |
| Face not consistent across photos | Normal on first run — InstantID needs a clear, front-facing primary photo |
| Generation takes >60s | Normal — InstantID cold start is ~15-20s, then ~15s per image |
| Stripe webhook 400 error | Wrong STRIPE_WEBHOOK_SECRET — re-copy from Stripe after deploy |
| Supabase 403 on upload | API routes must use SUPABASE_SERVICE_ROLE_KEY not anon key |
| Android app shows blank screen | Check `server.url` in capacitor.config.json points to live Vercel URL |
| Google Play rejects for AI content | Add clearer AI disclosure in store listing description |
| Play rejects for permissions | Verify no READ_MEDIA_IMAGES in AndroidManifest.xml |
| Pixel chat stops responding | Check ANTHROPIC_API_KEY is valid and has credits |
| Images never appear in results | Check Supabase storage bucket names match exactly: `generated-photos` |

---

## CHECKLIST — Before submitting to Google Play

- [ ] Age gate tested — confirms "18+" before any app access
- [ ] AI badge visible on every generated photo — cannot be hidden
- [ ] Report button on every generated photo — submits to Supabase reports table
- [ ] Watermark disclosure shown to free users before generation starts
- [ ] Privacy policy live at /privacy — describes photo deletion in 24hrs
- [ ] Terms of service live at /terms
- [ ] Both linked in footer and during onboarding
- [ ] No READ_MEDIA_IMAGES permission in AndroidManifest.xml
- [ ] SafeSearch blocks explicit content (test with Vision API)
- [ ] Stripe billing descriptor reads "SWIPESHOT" not generic
- [ ] Admin panel at /admin requires password
- [ ] Data safety form complete in Play Console
- [ ] Target audience set to 18+ in Play Console
- [ ] App rated appropriately in content rating questionnaire
- [ ] All screenshots accurate (no exaggerated claims)
- [ ] Full description doesn't say "fake photos" or "look better"
- [ ] targetSdkVersion = 35 in build.gradle

---

*SwipeShot — built with InstantID + SDXL via Replicate, Claude, Supabase, and Stripe.*
*Photos that look real because the technology actually works.*
