'use client'
import { create } from 'zustand'
import { persist } from 'zustand/middleware'

// Generate a stable anonymous ID that persists across the session
// but is never linked to a real user identity
function generateAnonId() {
  return 'anon-' + Math.random().toString(36).slice(2) + Date.now().toString(36)
}

export const useSessionStore = create(
  persist(
    (set, get) => ({
      // Stable anonymous user ID — generated once, persisted
      // Used when no Supabase auth. Same ID used everywhere in the session.
      anonId: generateAnonId(),
      setAnonId: (anonId) => set({ anonId }),

      // Auth (real Supabase user — optional)
      user: null,
      setUser: (user) => set({ user }),

      // Helper: returns real userId or stable anonId
      getUserId: () => {
        const s = get()
        return s.user?.id || s.anonId
      },

      // Upload step — NOT persisted (base64 photos are too large for localStorage)
      uploadedPhotos: [],
      setUploadedPhotos: (photos) => set({ uploadedPhotos: photos }),

      // Identity extraction (Claude vision)
      physicalProfile: null,
      setPhysicalProfile: (profile) => set({ physicalProfile: profile }),

      // Pixel chat — NOT persisted
      chatMessages: [],
      addChatMessage: (msg) => set((s) => ({ chatMessages: [...s.chatMessages, msg] })),
      setChatMessages: (msgs) => set({ chatMessages: msgs }),

      // The 3-step flow: who, age vibe, 3 vibes
      shoot: { gender: null, ageVibe: null, vibes: [] },
      setShoot: (patch) => set((s) => ({ shoot: { ...s.shoot, ...patch } })),
      personalityProfile: null,
      setPersonalityProfile: (profile) => set({ personalityProfile: profile }),

      // Session (DB record ID)
      sessionId: null,
      setSessionId: (id) => set({ sessionId: id }),

      // Generation results
      generatedPhotos: [],
      setGeneratedPhotos: (photos) => set({ generatedPhotos: photos }),

      // Tier
      isPremium: false,
      setIsPremium: (val) => set({ isPremium: val }),
      tier: 'free',  // display only; the server decides: 'free' | 'starter' | 'refresh' | 'vip'
      setTier: (t) => set({ tier: t, isPremium: t !== 'free' }),
      creditsRemaining: 0,
      setCreditsRemaining: (n) => set({ creditsRemaining: n }),

      // Compliance gates
      ageConfirmed: false,
      setAgeConfirmed: (val) => set({ ageConfirmed: val }),
      watermarkDisclosed: false,
      setWatermarkDisclosed: (val) => set({ watermarkDisclosed: val }),

      // Reset for new session — keeps anonId, ageConfirmed, isPremium
      resetSession: () => set({
        uploadedPhotos: [],
        physicalProfile: null,
        chatMessages: [],
        personalityProfile: null,
        sessionId: null,
        generatedPhotos: [],
        watermarkDisclosed: false,
        shoot: { gender: null, ageVibe: null, vibes: [] },
      }),
    }),
    {
      name: 'profilemuse-v2-session',
      // CRITICAL: only persist small safe values — never base64 photos
      partialize: (state) => ({
        anonId: state.anonId,           // stable anonymous ID
        ageConfirmed: state.ageConfirmed,
        isPremium: state.isPremium,
        tier: state.tier,
        creditsRemaining: state.creditsRemaining,
        user: state.user,
        sessionId: state.sessionId,
        shoot: state.shoot,
        // uploadedPhotos: EXCLUDED — base64 photos are 2-5MB each
        // chatMessages: EXCLUDED — not needed across page loads
        // generatedPhotos: EXCLUDED — re-fetched from API
      }),
    }
  )
)
