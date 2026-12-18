import './globals.css'
import { Toaster } from 'react-hot-toast'

export const metadata = {
  title: 'ProfileMuse · Photos that look like your best day',
  description: 'Natural, candid dating profile photos made from your own selfies. Free preview, one-time packs.',
}

export const viewport = { width: 'device-width', initialScale: 1, viewportFit: 'cover', themeColor: '#09090B' }

export default function RootLayout({ children }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <link rel="preload" href="/fonts/InstrumentSerif-Regular.woff2" as="font" type="font/woff2" crossOrigin="anonymous" />
        <link rel="preload" href="/fonts/Inter-var.woff2" as="font" type="font/woff2" crossOrigin="anonymous" />
      </head>
      <body className="min-h-screen bg-obsidian text-ink" suppressHydrationWarning>
        {children}
        <Toaster
          position="top-center"
          toastOptions={{
            style: { background: '#1B1B20', color: '#F7F7F5', border: '1px solid rgba(255,255,255,0.08)', fontSize: '14px', borderRadius: '14px' },
            success: { iconTheme: { primary: '#E2B86B', secondary: '#09090B' } },
          }}
        />
      </body>
    </html>
  )
}
