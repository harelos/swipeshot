/** @type {import('next').NextConfig} */
const nextConfig = {
  // Do NOT set output: 'export' here.
  // For Android: the Capacitor app points to the live Railway URL (server mode).
  // Static export is not needed and breaks API routes.
  images: {
    remotePatterns: [
    ],
    unoptimized: true,
  },
  experimental: {
    // Runs instrumentation.js at server start: the hourly privacy cleanup.
    instrumentationHook: true,
    serverComponentsExternalPackages: ['sharp'],
  },
}

module.exports = nextConfig
