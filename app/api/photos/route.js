import { supabaseAdmin } from '@/lib/supabase'

export const dynamic = 'force-dynamic'

export async function GET(request) {
  try {
    const { searchParams } = new URL(request.url)
    const sessionId = searchParams.get('sessionId')
    if (!sessionId) return Response.json({ error: 'Missing sessionId' }, { status: 400 })

    const sb = supabaseAdmin()
    const { data: photos, error } = await sb
      .from('generated_photos')
      .select('*')
      .eq('session_id', sessionId)
      .order('created_at', { ascending: true })

    if (error) {
      console.error('Photos DB query error:', error)
      throw error
    }

    console.log(`[Photos API] Found ${photos?.length || 0} photos for session ${sessionId}`)

    // Generate signed URLs with Replicate URL fallback
    const withUrls = await Promise.all((photos || []).map(async (photo) => {
      let url = null

      // Try Supabase signed URL first (if storage_path exists and is not empty)
      if (photo.storage_path && photo.storage_path !== '' && photo.storage_path !== 'pending') {
        try {
          const { data: urlData, error: urlError } = await sb.storage
            .from('generated-photos')
            .createSignedUrl(photo.storage_path, 3600)

          if (urlError) {
            console.warn(`[Photos API] Signed URL error for ${photo.storage_path}:`, urlError.message)
          } else {
            url = urlData?.signedUrl || null
          }
        } catch (e) {
          console.warn(`[Photos API] Signed URL exception for ${photo.storage_path}:`, e.message)
        }
      }

      // Fallback to Replicate delivery URL (persists for a reasonable time)
      if (!url && photo.replicate_url) {
        console.log(`[Photos API] Using Replicate URL fallback for photo ${photo.id}`)
        url = photo.replicate_url
      }

      return { ...photo, url }
    }))

    // Filter out photos with no displayable URL
    const displayable = withUrls.filter(p => p.url !== null)
    console.log(`[Photos API] Returning ${displayable.length} displayable photos`)

    return Response.json({ photos: displayable })
  } catch (err) {
    console.error('Photos fetch error:', err)
    return Response.json({ error: 'Failed to fetch photos' }, { status: 500 })
  }
}
