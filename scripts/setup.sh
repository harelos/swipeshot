#!/bin/bash
# ProfileMuse — one-command setup
# Usage: chmod +x scripts/setup.sh && ./scripts/setup.sh

set -e
echo ""
echo "🚀 ProfileMuse Setup"
echo "────────────────────────────────"

# Check Node
if ! command -v node &> /dev/null; then
  echo "❌ Node.js not found. Install from nodejs.org first."
  exit 1
fi
echo "✅ Node $(node -v)"

# Install dependencies
echo ""
echo "📦 Installing dependencies..."
npm install
echo "✅ Dependencies installed"

# Create .env.local from example if it doesn't exist
if [ ! -f .env.local ]; then
  cp .env.example .env.local
  echo "✅ Created .env.local from template"
else
  echo "⚠️  .env.local already exists — skipping (won't overwrite your keys)"
fi

echo ""
echo "────────────────────────────────"
echo "✅ Setup complete!"
echo ""
echo "NEXT STEPS:"
echo ""
echo "1. Fill in .env.local with your API keys"
echo "   (See README.md → API Keys Guide for step-by-step instructions)"
echo ""
echo "2. Run the database schema in Supabase SQL Editor:"
echo "   Copy-paste: scripts/seed-db.sql"
echo ""
echo "3. Create 2 storage buckets in Supabase Dashboard → Storage:"
echo "   • reference-photos  (private, 10MB max)"
echo "   • generated-photos  (private, 20MB max)"
echo ""
echo "4. Start the dev server:"
echo "   npm run dev"
echo ""
echo "5. Open http://localhost:3000"
echo ""
echo "────────────────────────────────"
echo "Need help? Check README.md"
echo ""
