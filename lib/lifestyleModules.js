const MODULES = {
  social_confident: `LIFESTYLE PHOTOGRAPHY DIRECTION:
- Environmental storytelling: subject shown in inhabited social environment with implied connection
- Competence moment: subject engaged skillfully and actively in their hobby
- Genuine candid laugh: completely unguarded expression, eyes crinkled at corners
- Adventure/lifestyle signal: scenic or characterful location context
- Compositional framing: slight low angle 5-10 degrees — adds natural presence in frame
- Styling: natural grooming, well-fitted casual clothing, activity-appropriate
- Color grade: warm tones, golden or natural light, slightly lifted blacks`,

  warm_authentic: `LIFESTYLE PHOTOGRAPHY DIRECTION:
- Genuine engagement: subject absorbed in activity, not performing for camera
- Environmental personality: location clearly reflects who they are (cafe, trail, studio, gym)
- Natural expression: relaxed, real smile or focused look — zero performance, zero posing
- Posture: upright, open, relaxed shoulders — communicates ease and confidence
- Light: window light, golden hour, or soft overcast — never harsh flash
- Color palette: natural, warm, earthy environment tones
- Color grade: slightly soft, warm — Kodak Portra 400 film aesthetic`,

  expressive_authentic: `LIFESTYLE PHOTOGRAPHY DIRECTION:
- Self-expression focus: subject engaged in something personally meaningful to them
- Interesting environment with strong visual character and personal significance
- Relaxed confidence: easy posture, genuine emotion — curiosity, joy, or focus
- Natural light, candid composition — never staged
- Authentic emotion appropriate to the activity`,
}

export function getLifestyleModule(photoGoal) {
  return MODULES[photoGoal] || MODULES.expressive_authentic
}
