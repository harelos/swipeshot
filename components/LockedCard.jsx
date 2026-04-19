'use client'
import { motion } from 'framer-motion'
import { Lock } from 'lucide-react'

export default function LockedCard({ index, onUnlock }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.05 }}
      onClick={onUnlock}
      className="relative aspect-[3/4] rounded-2xl overflow-hidden bg-surface cursor-pointer group"
    >
      {/* Blurred placeholder */}
      <div
        className="absolute inset-0 photo-locked"
        style={{
          background: 'linear-gradient(135deg, #2a1a2e, #1a2a2e, #2e1a1a)',
        }}
      />

      {/* Shimmer */}
      <div className="absolute inset-0 shimmer opacity-30" />

      {/* Lock overlay */}
      <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 group-hover:scale-105 transition-transform">
        <div
          className="w-10 h-10 rounded-full flex items-center justify-center"
          style={{ background: 'rgba(255,76,106,0.2)', border: '1px solid rgba(255,76,106,0.4)' }}
        >
          <Lock size={18} style={{ color: '#FF4C6A' }} />
        </div>
        <p className="text-xs text-white/70 font-medium">Unlock</p>
      </div>
    </motion.div>
  )
}
