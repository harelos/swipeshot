import './globals.css'
import { Toaster } from 'react-hot-toast'

export const metadata = {
  title: 'ProfileMuse — Photos that show the real you',
  description: 'AI-generated lifestyle photos for your dating profile. Built around your real face, your real life.',
}

export default function RootLayout({ children }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
      </head>
      <body className="min-h-screen bg-bg text-white" suppressHydrationWarning>
        {children}
        <Toaster
          position="top-center"
          toastOptions={{
            style: { background: '#1A1A1A', color: '#F5F5F5', border: '1px solid #2A2A2A' },
            success: { iconTheme: { primary: '#FF4C6A', secondary: '#0D0D0D' } },
          }}
        />
      </body>
    </html>
  )
}
