const CAMERA_PROFILES = {
  outdoor_lifestyle: `CAMERA & TECHNICAL SPECS:
Camera body: Sony A7R V (61MP full-frame sensor, 14-stop dynamic range)
Lens: Sony FE 85mm f/1.4 GM — focal length renders natural perspective, minimal distortion
Aperture: f/2.0 — subject sharp, background smoothly rendered, not obliterated
Shutter speed: 1/800s — freezes natural motion without blur
ISO: 200 — base ISO, full sensor detail, zero noise visible
Color science: Sony S-Gamut3.Cine color profile, graded to natural film-like tones
RAW processed in Lightroom: clarity +8, texture +12, dehaze +5, subtle warm grade
Sharpness: output-sharpened for print, full micro-detail visible at 100% crop
No vignetting. No HDR processing. No AI sharpening artifacts.`,

  hero_portrait: `CAMERA & TECHNICAL SPECS:
Camera body: Nikon Z8 (45.7MP full-frame BSI-CMOS, exceptional highlight recovery)
Lens: Nikkor Z 50mm f/1.2 S — natural field of view, razor-sharp center, gentle falloff
Aperture: f/1.8 — soft focus falloff on background, eyes critically sharp
Shutter speed: 1/500s
ISO: 100 — pure base ISO, maximum dynamic range for any lighting conditions
Color science: Nikon NLog processed to warm cinematic grade — golden highlights,
lifted shadows, skin tones preserved without color cast
Skin rendering: BSI sensor renders skin texture with exceptional micro-detail —
every pore, every fine hair visible and natural`,

  coffee_shop: `CAMERA & TECHNICAL SPECS:
Camera body: Leica SL3 (60MP, legendary Leica color science)
Lens: Leica Summilux-SL 50mm f/1.4 ASPH — clinical sharpness, 3D subject separation
Aperture: f/1.4 — available light, background falls to soft painterly bokeh
Shutter speed: 1/200s
ISO: 800 — Leica's exceptional high-ISO rendering: grain is present but filmic,
never digital noise, shadows retain color and detail
Color science: Leica M10 color signature — deep, slightly cool midtones,
clean highlights, skin tones with natural warmth
Rendering style: European editorial photography — precise, slightly moody`,

  active_sport: `CAMERA & TECHNICAL SPECS:
Camera body: Canon EOS R3 (24.1MP, 195-point AF, blackout-free at 30fps)
Lens: Canon RF 70-200mm f/2.8L IS USM at 135mm — reach compresses background
Aperture: f/2.8 — sharp throughout motion
Shutter speed: 1/2000s — freezes fast action completely, zero motion blur
ISO: 400 — clean, punchy rendering
Color science: Canon Cinema Picture Profile — saturated primaries, excellent
skin tones in mixed outdoor light
Style: sports editorial photography — dynamic, sharp, environmental storytelling`,

  social_group: `CAMERA & TECHNICAL SPECS:
Camera body: Fujifilm GFX 100S II (102MP medium format — most realistic sensor rendering)
Lens: Fujinon GF 80mm f/1.7 R WR — equivalent to 63mm full-frame, stunningly natural perspective
Aperture: f/2.5 — multiple people in moderate focus, subject sharpest
Shutter speed: 1/400s
ISO: 400
Color science: Fujifilm Classic Neg film simulation — the closest digital approximation
to Kodak Portra 400, which is the gold standard for candid social photography.
Skin tones: warm, slightly desaturated, lifted blacks, gentle grain that reads as analog film.
Medium format rendering: objects have unmistakable 3D depth and micro-texture impossible
to mistake for AI generation or phone photography.`,
}

const LIGHTING_PROFILES = {
  golden_hour: `LIGHTING:
Primary: direct late-afternoon sun at 15-25 degree elevation angle,
coming from camera-left at 45 degrees — creates long shadows, warm key light
Color temperature: 3200K-3800K — deep gold, not orange-shifted
Quality: hard directional light with natural diffusion from atmospheric haze
Rim light: sun creates natural hair light on opposite side — edges glow with backlight separation
Shadows: long, soft-edged directional shadows falling to camera-right
Fill: ambient skylight at 7500K fills shadow side softly — 4:1 key-to-fill ratio
Catchlights: single sun catchlight in eyes at 1-2 o'clock position
Ground bounce: warm reflective bounce light lifting lower face — eliminates undereye shadows
Skin rendering: warm, golden, healthy — all texture visible, pores lit from side`,

  overcast: `LIGHTING:
Primary: overcast sky acting as massive softbox — 180-degree ambient wrap
Color temperature: 5500K-6500K — clean daylight, accurate skin tones
Quality: completely shadowless from above, slight gradient from sky to ground
Catchlights: large soft wraparound catchlight across upper iris — eyes appear luminous and alive
Skin rendering: even illumination reveals every surface detail — fine hairs, pores, texture
Contrast: low overall, elevated in post — retains all detail in both directions
Note: overcast light reads as genuine, unstaged documentary photography`,

  window_light: `LIGHTING:
Primary: large north-facing window, 1.5-2m from subject, at 90 degrees to camera axis
Key light quality: diffused through glass — large soft source, directional shadow on far cheek
Key light color temperature: 5500K-6000K clean daylight, no colour cast
Shadow side: natural room ambient provides 5:1 key-to-fill ratio — deep but not black
Catchlights: single tall rectangular window catchlight in eyes at 9 or 3 o'clock
Background: interior room falls off naturally 2-3 stops darker than subject
Practical lights: any visible lamps in background slightly warm (2700K-3000K)
Skin: directional microdetail on lit side, fine hairs on skin visible, natural under-eye detail`,

  midday: `LIGHTING:
Primary: high-angle direct sun at 60-70 degree elevation (10am-2pm)
Mitigation: slight overcast or thin cloud diffusing direct sun — edges present but not harsh
Color temperature: 5800K-6200K — clean, bright, punchy
Shadows: short, directly below features — gives athletic, strong rendering
Fill: ambient sky reflection — natural fill
Catchlights: sun at high position creates catchlight at 12 o'clock — energetic, direct`,

  morning: `LIGHTING:
Soft morning light — diffused, gentle. Color temp: 5200K-5600K.
No harsh shadows. Window or soft outdoor overcast quality.
Warm but not orange — clean, fresh, natural. Eyes catch soft ambient light.`,

  afternoon: `LIGHTING:
Mid-afternoon directional sun or large window. Color temp: 4800K-5200K.
Moderate shadows, comfortable contrast. Natural and unforced.`,

  evening: `LIGHTING:
Warm indoor practical lighting — restaurant or bar ambience.
Color temp: 2700K-3200K Edison/candlelight. Deep shadows, warm key.
Skin: warm, inviting. Background: rich dark ambient with layers of warm light sources.
Multiple practical light sources visible — layered depth.`,
}

export function getCameraProfile(sceneType) {
  const aliases = {
    nature_hiking: 'outdoor_lifestyle',
    urban_street: 'outdoor_lifestyle',
    travel_location: 'hero_portrait',
    cooking_kitchen: 'coffee_shop',
  }
  const key = aliases[sceneType] || sceneType
  return CAMERA_PROFILES[key] || CAMERA_PROFILES.outdoor_lifestyle
}

export function getLightingProfile(sceneType, timeOfDay) {
  return LIGHTING_PROFILES[timeOfDay] || LIGHTING_PROFILES.overcast
}
