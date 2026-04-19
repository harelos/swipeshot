'use client'
import { useEffect, useState } from 'react'

// Admin page fetches reports via a protected API route (service role, server-side)
// Password check happens client-side — fine for an internal tool
// For production: add Vercel password protection or Supabase auth on this route

export default function AdminPage() {
  const [reports, setReports] = useState([])
  const [loading, setLoading] = useState(false)
  const [password, setPassword] = useState('')
  const [authed, setAuthed] = useState(false)
  const [error, setError] = useState('')

  const ADMIN_PASS = process.env.NEXT_PUBLIC_ADMIN_PASSWORD || 'swipeshot-admin'

  function handleAuth() {
    if (password === ADMIN_PASS) {
      setAuthed(true)
      setError('')
    } else {
      setError('Wrong password')
    }
  }

  useEffect(() => {
    if (!authed) return
    setLoading(true)
    fetch('/api/admin/reports', {
      headers: { 'x-admin-key': password }
    })
      .then(r => r.json())
      .then(d => setReports(d.reports || []))
      .catch(console.error)
      .finally(() => setLoading(false))
  }, [authed])

  async function markReviewed(id) {
    await fetch('/api/admin/reports', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json', 'x-admin-key': password },
      body: JSON.stringify({ id }),
    })
    setReports(r => r.filter(rep => rep.id !== id))
  }

  if (!authed) {
    return (
      <main className="min-h-screen flex items-center justify-center px-5">
        <div className="bg-surface border border-border rounded-2xl p-6 w-full max-w-sm">
          <h1 className="font-bold text-lg mb-4">Admin</h1>
          <input type="password" value={password} onChange={e => setPassword(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && handleAuth()}
            placeholder="Password" autoFocus
            className="w-full bg-bg border border-border rounded-xl px-4 py-3 text-sm mb-2 focus:outline-none focus:border-accent/50" />
          {error && <p className="text-red-400 text-xs mb-2">{error}</p>}
          <button onClick={handleAuth} className="w-full py-3 rounded-xl font-medium text-sm text-white"
            style={{ background: '#FF4C6A' }}>
            Enter
          </button>
        </div>
      </main>
    )
  }

  return (
    <main className="max-w-2xl mx-auto px-5 py-8">
      <h1 className="font-bold text-xl mb-6">Moderation Queue ({reports.length})</h1>
      {loading ? (
        <p className="text-muted">Loading…</p>
      ) : reports.length === 0 ? (
        <div className="bg-surface border border-border rounded-2xl p-6 text-center">
          <p className="text-2xl mb-2">✅</p>
          <p className="text-muted text-sm">Queue is clear.</p>
        </div>
      ) : (
        <div className="space-y-3">
          {reports.map(report => (
            <div key={report.id} className="bg-surface border border-border rounded-2xl p-4">
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-xs px-2 py-0.5 rounded-full bg-border text-muted">{report.content_type}</span>
                    <span className="text-xs text-muted">{new Date(report.created_at).toLocaleString()}</span>
                  </div>
                  <p className="text-sm font-mono text-muted truncate">ID: {report.content_id}</p>
                  <p className="text-sm mt-1">{report.reason}</p>
                </div>
                <button onClick={() => markReviewed(report.id)}
                  className="flex-shrink-0 px-3 py-1.5 rounded-xl text-xs font-medium border border-border hover:border-green-500 hover:text-green-400 transition-colors">
                  Reviewed
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </main>
  )
}
