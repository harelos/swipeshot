'use client'
import { useEffect, useState } from 'react'
import { apiFetch } from '@/lib/apiFetch'

// Admin page fetches reports via a protected API route (service role, server-side)
// Password check happens client-side — fine for an internal tool
// For production: protect this route with Firebase-admin authorization.

export default function AdminPage() {
  const [reports, setReports] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    setLoading(true)
    apiFetch('/api/admin/reports')
      .then(async r => {
        if (!r.ok) throw new Error(r.status === 401 ? 'Admin access is required.' : 'Could not load reports.')
        return r.json()
      })
      .then(d => { setReports(d.reports || []); setError('') })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  async function markReviewed(id) {
    const response = await apiFetch('/api/admin/reports', {
      method: 'PATCH',
      body: JSON.stringify({ id }),
    })
    if (!response.ok) { setError('Could not update this report.'); return }
    setReports(r => r.filter(rep => rep.id !== id))
  }

  return (
    <main className="max-w-2xl mx-auto px-5 py-8">
      <h1 className="font-bold text-xl mb-6">Moderation Queue ({reports.length})</h1>
      {error && <div className="mb-4 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300">{error}</div>}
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
