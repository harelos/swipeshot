/** @type {import('next').NextConfig} */
const nextConfig = {
  // Do NOT set output: 'export' here.
  // For Android: the Capacitor app points to your live Vercel URL (server mode).
  // Static export is not needed and breaks API routes.
  images: {
    remotePatterns: [
      { protocol: 'https', hostname: '*.supabase.co' },
    ],
    unoptimized: true,
  },
  experimental: {
    serverActions: { allowedOrigins: ['localhost:3000'] },
  },
}

module.exports = nextConfig
