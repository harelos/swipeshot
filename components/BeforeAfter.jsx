'use client'
import { useCallback, useEffect, useRef, useState } from 'react'

/**
 * Before / After drag slider. Drag anywhere on the photo (finger or mouse),
 * or use the arrow keys on the handle. Vertical page scroll still works.
 */
export default function BeforeAfter({ before, after, beforeLabel = 'Phone selfie', afterLabel = 'ProfileMuse', alt = '', onFirstDrag, className = '' }) {
  const box = useRef(null)
  const [pos, setPos] = useState(50)
  const dragging = useRef(false)
  const dragged = useRef(false)

  const setFromX = useCallback((clientX) => {
    const r = box.current?.getBoundingClientRect()
    if (!r) return
    const p = ((clientX - r.left) / r.width) * 100
    setPos(Math.max(3, Math.min(97, p)))
    if (!dragged.current) { dragged.current = true; onFirstDrag?.() }
  }, [onFirstDrag])

  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
    let frame = 0
    const start = performance.now()
    const tick = (t) => {
      if (dragged.current) return
      const k = Math.min(1, (t - start - 700) / 1400)
      if (k > 0) setPos(50 - Math.sin(k * Math.PI) * 14)
      if (k < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [])

  function down(e) {
    dragging.current = true
    box.current?.setPointerCapture?.(e.pointerId)
    setFromX(e.clientX)
  }
  function move(e) { if (dragging.current) setFromX(e.clientX) }
  function up() { dragging.current = false }
  function key(e) {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault()
      dragged.current = true
      setPos((p) => Math.max(3, Math.min(97, p + (e.key === 'ArrowLeft' ? -5 : 5))))
    }
  }

  return (
    <div
      ref={box}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      className={`relative select-none overflow-hidden rounded-[20px] border border-line bg-surface ${className}`}
      style={{ touchAction: 'pan-y' }}
      data-testid="before-after"
    >
      <img src={after} alt={alt ? `${alt}, after` : ''} className="absolute inset-0 h-full w-full object-cover" draggable={false} />
      <img
        src={before}
        alt={alt ? `${alt}, before` : ''}
        className="absolute inset-0 h-full w-full object-cover"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
        draggable={false}
      />
      <span className="glass absolute left-3 top-3 rounded-full px-3 py-1 text-xs text-ink">{beforeLabel}</span>
      <span className="glass absolute right-3 top-3 rounded-full px-3 py-1 text-xs text-ink">{afterLabel}</span>
      <div className="pointer-events-none absolute inset-y-0" style={{ left: `${pos}%` }}>
        <div className="absolute inset-y-0 -translate-x-1/2 bg-ink/90" style={{ width: 1.5 }} />
      </div>
      <button
        type="button"
        role="slider"
        aria-label="Compare before and after"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pos)}
        onKeyDown={key}
        className="glass absolute top-1/2 flex h-12 w-12 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full text-ink shadow-[0_8px_30px_rgba(0,0,0,0.45)]"
        style={{ left: `${pos}%` }}
      >
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M9 6l-5 6 5 6M15 6l5 6-5 6" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
      </button>
    </div>
  )
}
