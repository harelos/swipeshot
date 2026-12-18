/**
 * The 8 visual vibes. Step 2 of onboarding shows the first 6; the Full Profile
 * Refresh and Studio VIP packs add the last 2. Scenes describe setting,
 * wardrobe, light and moment, never the face (the model takes the face from
 * the reference selfie). Shot like a friend with a 35mm camera, not a studio.
 */
export const VIBES = [
  { id: 'golden_hour', label: 'Golden Hour Outdoors', onboarding: true, scenes: [
    'Candid 35mm photo in a city park at golden hour, low warm sun from behind, walking toward the camera mid-laugh, wearing a light linen shirt, soft lens flare, trees softly out of focus.',
    'Sitting on low stone steps at sunset, forearms on knees, relaxed half smile, warm side light, wearing a simple knit sweater, natural film grain.',
    'Leaning on a wooden railing by a lake at golden hour, looking just past the camera, breeze in the hair, wearing a casual jacket, gentle backlight.',
    'Walking a quiet tree-lined street in late afternoon light, glancing back over the shoulder, wearing a clean everyday outfit, long shadows.',
  ] },
  { id: 'coffee_city', label: 'Coffee & City Candid', onboarding: true, scenes: [
    'Window seat in a small specialty coffee shop, morning daylight, holding a ceramic cup with both hands, looking out the window, wearing a crewneck sweater, film tones.',
    'Crossing a city street at a crosswalk, candid mid-step, wearing a tailored coat, storefronts softly blurred, overcast soft light.',
    'Standing at a bakery counter, turning toward the camera with an easy smile, wearing a denim jacket, warm interior light.',
    'Sitting at an outdoor cafe table on a sidewalk, reading a paperback, wearing sunglasses pushed up on the head, dappled light.',
  ] },
  { id: 'travel', label: 'Travel & Adventure', onboarding: true, scenes: [
    'At a scenic mountain overlook on a hike, wearing a technical shell jacket and a small backpack, wind in the hair, candid profile, vast valley behind.',
    'Wandering a narrow old-town street abroad, colorful facades, wearing a light overshirt, looking up at the buildings, natural daylight.',
    'Sitting on the edge of a dock by clear water, feet dangling, wearing shorts and a linen shirt, bright midday light, relaxed smile.',
    'Train window seat, looking out at passing landscape, soft window light, wearing a casual hoodie, candid and calm.',
  ] },
  { id: 'smart_evening', label: 'Smart Evening', onboarding: true, scenes: [
    'Evening at a warm cocktail bar, seated at the counter, wearing a dark blazer over a crisp shirt, amber bokeh lights, candid smile toward someone off camera.',
    'Rooftop terrace at blue hour, city lights behind, wearing an elegant evening outfit, holding a glass, relaxed confident posture.',
    'Walking out of a restaurant at night, street lights and reflections, wearing a long coat, mid-laugh, slight motion.',
    'Seated at a candlelit dinner table, leaning in with an engaged expression, wearing a fitted dark outfit, warm candlelight.',
  ] },
  { id: 'fitness', label: 'Fitness & Active', onboarding: true, scenes: [
    'Morning run on a waterfront path, mid-stride, wearing running gear, early sunlight, candid and energetic, slight motion blur in the background.',
    'Rock climbing gym, chalked hands, resting between climbs with a smile, wearing athletic wear, bright natural light from big windows.',
    'Cycling on a quiet country road, stopped and looking back toward the camera, wearing a cycling jersey, open sky.',
    'Yoga mat on a sunny park lawn, sitting after a session, relaxed and smiling, wearing activewear, soft morning light.',
  ] },
  { id: 'creative_studio', label: 'Creative Studio', onboarding: true, scenes: [
    'In a sunlit creative studio, sketching in a notebook at a big wooden table, wearing a canvas apron, paint jars and plants around, soft window light.',
    'Playing an acoustic guitar on a vintage sofa, eyes down on the strings, warm lamp light, wearing a relaxed shirt.',
    'Browsing records in a small vinyl shop, holding up an album, candid smile, wearing a casual jacket, warm shop light.',
    'In a home kitchen chopping vegetables for dinner, wearing a simple tee, warm evening light, laughing at something off camera.',
  ] },
  { id: 'beach', label: 'Beach & Summer', onboarding: false, scenes: [
    'Walking along the shoreline at sunset, barefoot, wearing a loose linen shirt, gentle waves, warm backlight.',
    'Sitting on a beach towel with sunglasses, relaxed laugh, wearing summer clothes, bright clean daylight, blue sea behind.',
    'Standing on a wooden pier in summer, wind in the hair, wearing a casual shirt, clear sky.',
  ] },
  { id: 'friends_social', label: 'Friends & Social', onboarding: false, scenes: [
    'Laughing at a picnic in a park with friends whose faces are out of frame or blurred, wearing a casual outfit, golden afternoon light.',
    'Backyard barbecue, holding a drink and smiling at someone off camera, other people softly blurred, warm evening light.',
    'Board game night at a friend\'s table, mid-laugh, warm lamp light, other people only partly in frame and blurred.',
  ] },
]

export const ONBOARDING_VIBES = VIBES.filter((v) => v.onboarding)
const BY_ID = Object.fromEntries(VIBES.map((v) => [v.id, v]))

export function vibeById(id) { return BY_ID[id] || null }

export function sanitizeVibes(ids) {
  const out = []
  for (const id of Array.isArray(ids) ? ids : []) if (BY_ID[id] && !out.includes(id)) out.push(id)
  return out
}

/** Vibes a pack covers: her picks first, then the rest, up to the pack's count. */
export function vibesForPack(picked, vibeCount) {
  const mine = sanitizeVibes(picked)
  const rest = VIBES.map((v) => v.id).filter((id) => !mine.includes(id))
  return [...mine, ...rest].slice(0, Math.max(1, vibeCount))
}

/** Round-robin scene plan: count scenes spread across the vibes. */
export function scenePlan(vibeIds, count, offset = 0) {
  const ids = vibeIds.filter((id) => BY_ID[id])
  if (!ids.length || count <= 0) return []
  const plan = []
  for (let i = 0; i < count; i++) {
    const vibe = BY_ID[ids[(i + offset) % ids.length]]
    const round = Math.floor((i + offset) / ids.length)
    plan.push({ vibe: vibe.id, sceneText: vibe.scenes[round % vibe.scenes.length] })
  }
  return plan
}

export const GENDERS = [
  { id: 'man', label: 'Man' },
  { id: 'woman', label: 'Woman' },
  { id: 'nonbinary', label: 'Non-binary' },
]
export const AGE_VIBES = [
  { id: '20s', label: '20s' },
  { id: '30s', label: '30s' },
  { id: '40s', label: '40s' },
  { id: '50plus', label: '50+' },
]

/** Server-side: only known values from the 3-step flow reach a prompt. */
export function sanitizeShootProfile(input = {}) {
  const gender = GENDERS.some((g) => g.id === input.gender) ? input.gender : null
  const ageVibe = AGE_VIBES.some((a) => a.id === input.ageVibe) ? input.ageVibe : null
  const vibes = sanitizeVibes(input.vibes).filter((id) => BY_ID[id].onboarding).slice(0, 3)
  if (!gender || !ageVibe || vibes.length !== 3) return null
  const photo_goal = gender === 'man' ? 'social_confident' : gender === 'woman' ? 'warm_authentic' : 'expressive_authentic'
  return { gender, ageVibe, vibes, photo_goal, source: 'tap_flow_v1' }
}

export function subjectPhrase(profile) {
  const age = { '20s': 'in their twenties', '30s': 'in their thirties', '40s': 'in their forties', '50plus': 'in their fifties' }[profile?.ageVibe] || ''
  const who = { man: 'a man', woman: 'a woman', nonbinary: 'a person' }[profile?.gender] || 'a person'
  return `Subject: ${who} ${age}, styled naturally for their age.`.replace(/\s+/g, ' ')
}
