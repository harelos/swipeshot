'use client'

export function LockGlyph({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="5" y="10.5" width="14" height="9.5" rx="2.2" stroke="currentColor" strokeWidth="1.6" />
      <path d="M8.5 10.5V8a3.5 3.5 0 017 0v2.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  )
}

/** The small "AI" label every generated photo carries (13 px, never smaller). */
export function AiBadge() {
  return <span className="glass pointer-events-none absolute left-2 top-2 z-10 select-none rounded-md px-1.5 py-0.5 text-[13px] font-medium leading-none text-ink/85">AI</span>
}

/**
 * One photo tile. Locked photos arrive from the server as a 40 px copy and are
 * softened again here (blur 10px), so the real photo is never in the page.
 */
export default function PhotoCard({ photo, index = 0, onOpen, label, busy = false, className = '' }) {
  const locked = Boolean(photo.locked)
  return (
    <button
      type="button"
      onClick={() => !locked && onOpen?.(photo)}
      disabled={locked && !onOpen}
      aria-label={locked ? 'Locked photo' : `Open photo ${index + 1}`}
      data-testid={locked ? 'photo-locked' : 'photo-open'}
      className={`relative block aspect-[4/5] w-full overflow-hidden rounded-2xl border border-line bg-surface text-left ${className}`}
    >
      <img src={photo.url} alt={locked ? '' : `Photo ${index + 1}`} loading={index > 3 ? 'lazy' : 'eager'} draggable={false}
        className={`h-full w-full object-cover ${locked ? 'photo-locked' : ''}`} />
      {!locked && <AiBadge />}
      {locked && (
        <span className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-ink/90">
          <span className="glass flex h-10 w-10 items-center justify-center rounded-full"><LockGlyph /></span>
          <span className="text-[13px] font-medium drop-shadow">HD in any pack</span>
        </span>
      )}
      {label && !locked && <span className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 to-transparent px-3 pb-2.5 pt-8 text-[13px] text-ink/90">{label}</span>}
      {busy && <span className="absolute inset-0 flex items-center justify-center bg-black/55 text-[13px]">New take developing…</span>}
    </button>
  )
}
