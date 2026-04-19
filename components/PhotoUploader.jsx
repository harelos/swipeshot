'use client'
import { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import { X, Camera, CheckCircle } from 'lucide-react'
import toast from 'react-hot-toast'

export default function PhotoUploader({ photos, setPhotos }) {
  const [loading, setLoading] = useState(false)

  const onDrop = useCallback((acceptedFiles, rejectedFiles) => {
    if (rejectedFiles.length > 0) {
      toast.error('Only JPEG/PNG files under 10MB, please.')
      return
    }

    const remaining = 6 - photos.length
    const toAdd = acceptedFiles.slice(0, remaining)

    setLoading(true)
    const readers = toAdd.map(file => new Promise((resolve) => {
      const reader = new FileReader()
      reader.onload = (e) => {
        const result = e.target.result
        const base64 = result.split(',')[1]
        resolve({ file, preview: result, base64, name: file.name })
      }
      reader.readAsDataURL(file)
    }))

    Promise.all(readers).then(newPhotos => {
      const currentPhotos = Array.isArray(photos) ? photos : []
      setPhotos([...currentPhotos, ...newPhotos].slice(0, 6))
      setLoading(false)
    })
  }, [photos, setPhotos])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/jpeg': ['.jpg', '.jpeg'], 'image/png': ['.png'] },
    maxSize: 10 * 1024 * 1024,
    maxFiles: 6 - photos.length,
    disabled: photos.length >= 6,
  })

  function removePhoto(idx) {
    const currentPhotos = Array.isArray(photos) ? photos : []
    setPhotos(currentPhotos.filter((_, i) => i !== idx))
  }

  return (
    <div className="space-y-4">
      {/* Dropzone */}
      {(!Array.isArray(photos) || photos.length < 6) && (
        <div
          {...getRootProps()}
          className={`border-2 border-dashed rounded-2xl p-8 text-center cursor-pointer transition-all duration-200 ${
            isDragActive
              ? 'border-accent bg-accent/10'
              : 'border-border hover:border-white/30 hover:bg-white/5'
          }`}
        >
          <input {...getInputProps()} />
          <Camera className="mx-auto mb-3 text-muted" size={32} />
          {isDragActive ? (
            <p className="text-accent font-medium">Drop them here ✓</p>
          ) : (
            <>
              <p className="font-medium mb-1">
                {photos.length === 0 ? 'Drop your selfies here' : 'Add more photos'}
              </p>
              <p className="text-muted text-sm">
                or tap to pick from your gallery
              </p>
              <p className="text-muted text-xs mt-2">
                {photos.length}/6 photos · JPEG or PNG · max 10MB each
              </p>
            </>
          )}
        </div>
      )}

      {/* Photo grid */}
      <AnimatePresence>
        {Array.isArray(photos) && photos.length > 0 && (
          <div className="grid grid-cols-3 gap-3">
            {photos.map((photo, idx) => (
              <motion.div
                key={idx}
                initial={{ opacity: 0, scale: 0.8 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.8 }}
                className="relative aspect-[3/4] rounded-xl overflow-hidden bg-surface"
              >
                <img
                  src={photo.preview}
                  alt={`Upload ${idx + 1}`}
                  className="w-full h-full object-cover"
                />
                {/* Remove button */}
                <button
                  onClick={() => removePhoto(idx)}
                  className="absolute top-1.5 right-1.5 w-6 h-6 rounded-full bg-black/70 flex items-center justify-center hover:bg-red-500 transition-colors"
                >
                  <X size={12} />
                </button>
                {/* Check badge */}
                <div className="absolute bottom-1.5 left-1.5">
                  <CheckCircle size={16} className="text-green-400 drop-shadow" />
                </div>
              </motion.div>
            ))}

            {/* Empty slots */}
            {Array.from({ length: Math.max(0, 3 - photos.length) }).map((_, i) => (
              <div
                key={`empty-${i}`}
                className="aspect-[3/4] rounded-xl border-2 border-dashed border-border flex items-center justify-center"
              >
                <span className="text-muted text-xs">+</span>
              </div>
            ))}
          </div>
        )}
      </AnimatePresence>


    </div>
  )
}
