'use client'
import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Download, Flag, X, ZoomIn, RefreshCw } from 'lucide-react'
import { useSessionStore } from '@/store/sessionStore'
import { apiFetch } from '@/lib/apiFetch'
import toast from 'react-hot-toast'

export default function PhotoCard({ photo, index, onRevision }) {
  const { getUserId } = useSessionStore()
  const [reporting, setReporting] = useState(false)
  const [reported, setReported] = useState(false)
  const [lightbox, setLightbox] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [revising, setRevising] = useState(false)

  async function handleReport() {
    if (reported) return
    try {
      await apiFetch('/api/report', {
        method: 'POST',
        body: JSON.stringify({ reporterUserId: getUserId(), contentType: 'photo', contentId: photo.id, reason: 'User reported' }),
      })
      setReported(true)
      setReporting(false)
      toast.success("Reported. We'll review it.")
    } catch {
      toast.error("Couldn't submit report. Try again.")
    }
  }

  async function handleDownload() {
    if (downloading) return
    setDownloading(true)
    try {
      const res = await fetch(photo.url)
      const blob = await res.blob()
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob)
      a.download = `swipeshot-${index + 1}.jpg`
      a.click()
      URL.revokeObjectURL(a.href)
    } catch {
      toast.error('Download failed. Try again.')
    } finally {
      setDownloading(false)
    }
  }

  return (
    <>
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
        transition={{ delay: index * 0.06 }}
        className="relative aspect-[3/4] rounded-2xl overflow-hidden bg-surface group">
        <img src={photo.url} alt={`Generated photo ${index + 1}`} className="w-full h-full object-cover" loading="lazy" />

        {photo.is_watermarked && (
          <div className="absolute bottom-2 right-2 bg-black/60 rounded px-1.5 py-0.5 text-xs text-white/70 font-medium pointer-events-none select-none">
            SwipeShot
          </div>
        )}

        {/* AI badge — compliance requirement, always visible */}
        <div className="absolute top-2 left-2 bg-black/70 rounded-md px-1.5 py-0.5 text-[10px] text-white/80 font-medium pointer-events-none select-none z-10">
          AI
        </div>

        <div className="absolute inset-0 bg-black/0 group-hover:bg-black/40 transition-all duration-200 flex items-center justify-center gap-3 opacity-0 group-hover:opacity-100">
          <button onClick={() => setLightbox(true)}
            className="w-9 h-9 rounded-full bg-white/20 backdrop-blur-sm flex items-center justify-center hover:bg-white/30 transition-colors">
            <ZoomIn size={16} />
          </button>
          <button onClick={handleDownload} disabled={downloading}
            className="w-9 h-9 rounded-full flex items-center justify-center transition-colors disabled:opacity-50"
            style={{ background: '#FF4C6A' }}>
            <Download size={16} />
          </button>
          {onRevision && (
            <button onClick={() => { if (!revising) onRevision(photo.id); setRevising(true) }} disabled={revising}
              className="w-9 h-9 rounded-full bg-white/20 backdrop-blur-sm flex items-center justify-center hover:bg-amber-500/50 transition-colors disabled:opacity-50"
              title="Regenerate this photo (1 Shot)">
              <RefreshCw size={14} className={revising ? 'animate-spin' : ''} />
            </button>
          )}
          <button onClick={() => setReporting(true)}
            className="w-9 h-9 rounded-full bg-white/20 backdrop-blur-sm flex items-center justify-center hover:bg-red-500/50 transition-colors">
            <Flag size={14} />
          </button>
        </div>

        <AnimatePresence>
          {reporting && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="absolute inset-0 bg-black/80 flex flex-col items-center justify-center p-4 gap-3">
              <p className="text-sm text-center">Report this image?</p>
              <div className="flex gap-2 w-full">
                <button onClick={() => setReporting(false)} className="flex-1 py-2 rounded-xl border border-border text-sm">Cancel</button>
                <button onClick={handleReport} className="flex-1 py-2 rounded-xl bg-red-500 text-sm font-medium">Report</button>
              </div>
            </motion.div>
          )}
          {reported && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}
              className="absolute inset-0 bg-black/60 flex items-center justify-center">
              <span className="text-xs text-muted bg-surface px-3 py-1.5 rounded-full">Reported ✓</span>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>

      <AnimatePresence>
        {lightbox && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-4"
            onClick={() => setLightbox(false)}>
            <button className="absolute top-4 right-4 w-10 h-10 rounded-full bg-white/10 flex items-center justify-center">
              <X size={20} />
            </button>
            <motion.img initial={{ scale: 0.9 }} animate={{ scale: 1 }}
              src={photo.url} alt="Full size"
              className="max-h-[90vh] max-w-full rounded-2xl object-contain"
              onClick={e => e.stopPropagation()} />
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}
