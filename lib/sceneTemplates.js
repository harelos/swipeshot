export function getSceneTemplate(sceneType, profile) {
  const hobbies = profile?.hobbies || []
  const travel = profile?.travel || []
  const hobby1 = hobbies[0] || 'their passion'
  const place = travel[0] || 'an interesting city'

  const templates = {
    hero_portrait: `SCENE:
Simple characterful environment — textured wall or window with natural light or outdoor bokeh background.
Subject looking directly into lens — confident, relaxed, genuine expression.
Expression: slight natural smile or neutral confident look. No forced grin. No duck face.
Lens: 85mm at f/1.8 — face fills 60% of frame, background smooth bokeh.
This is the MAIN PROFILE PHOTO: recognizable face, clean background, strong eye contact,
perfect skin exposure, eyes critically sharp. This photo appears first on their dating profile.`,

    outdoor_lifestyle: `SCENE:
Location: outdoor lifestyle environment connected to ${hobby1}.
Subject: mid-activity, genuinely engaged — not posing for camera, absorbed in what they're doing.
Background: natural environment at f/2.0 — readable but painterly.
Depth layers: sharp foreground environmental detail, sharp subject, soft background.
Environmental storytelling: location feels specific, inhabited, real — not stock-photo generic.
Clothing: activity-appropriate, well-fitting, natural colors. No visible logos.`,

    coffee_shop: `SCENE:
Location: independent specialty coffee shop — exposed brick walls, pendant Edison bulbs,
worn timber tables, a La Marzocco espresso machine visible in shallow background,
plants on windowsill, slight steam from coffee cup on table.
Subject: seated at small round table near window, 3/4 body visible.
Activity: reading, writing in notebook, or thoughtfully looking toward window — absorbed, not performing.
Depth: sharp foreground (coffee cup, table), sharp subject, soft background (counter, other patrons).
Color: warm amber Edison bulbs mixing with cool daylight window — slight desaturated film look.`,

    social_group: `SCENE:
Location: busy restaurant or bar — upscale casual, warm lighting, lively atmosphere.
Subject: laughing genuinely at something just said — head slightly back, eyes crinkled, completely unguarded.
Other people: 2-3 other people visible, faces softly blurred at f/2.5 — real social context.
Table: food or drinks present — adds lifestyle signal.
Body language: relaxed, turned toward others, open — communicates social ease.
Depth: table items foreground, subject sharp midground, restaurant life in background.`,

    active_sport: `SCENE:
Location: environment for ${hobby1} — could be gym, trail, court, outdoor climbing wall, pool, beach.
Subject: captured mid-movement — actual exertion visible, not a posed athletic stance.
Real effort: brow slightly furrowed, muscles engaged, motion present in clothing/hair.
Sweat: light perspiration on skin — marker of reality, not to be removed.
Clothing: appropriate activewear, well-fitted, no visible logos.
Camera: 1/2000s — every detail frozen in motion, environment sharp and identifiable.`,

    travel_location: `SCENE:
Location: ${place} — specific environment, unmistakably that place.
Subject: experiencing the place — looking at view, walking, or sitting at a viewpoint.
NOT posing directly in front of landmark like a tourist photo. Location is context, not backdrop.
Local environmental detail: specific to that place — architecture, flora, food, atmosphere.
Expression: genuine discovery, appreciation, or curiosity — not looking at camera.
Framing: environmental portrait — 50% subject, 50% location visible and meaningful.`,

    cooking_kitchen: `SCENE:
Location: well-equipped home kitchen — natural stone countertops, open shelving with real used cookware,
herbs in pots on windowsill, soft diffused natural light from kitchen window above sink.
A real kitchen — not a show kitchen. Looks lived-in.
Subject: actively cooking — chopping, stirring, tasting — hands engaged, eyes focused on food, concentration visible.
Detail: steam rising from pan, knife on board, fresh ingredients scattered — proving activity is real.
CRITICAL — HANDS: Subject's hands are clearly visible and anatomically correct.
Five fingers per hand. Natural knuckle detail. Correct proportions. No extra digits. No missing joints.
Hands are a critical realism marker — they must be perfect.`,

    urban_street: `SCENE:
Location: interesting city street — cobblestone, architectural detail, local character.
Avoid generic tourist zones. Use: back streets, local neighborhoods, interesting architecture.
Time: late afternoon, low sun casting long shadows across the street surface.
Subject: walking toward camera or caught mid-turn — genuine motion, not a posed stop.
Background: city life in motion — blurred pedestrians, vehicles, layers of architecture.
Scale: subject 50-60% of frame — city context visible and meaningful around them.`,

    nature_hiking: `SCENE:
Location: ${travel.length > 0 ? `trail near ${place}` : 'mountain trail, coastal path, or forested trail'}.
Time: golden hour — sun at 20 degrees elevation, long shadows, warm directional light.
Subject: mid-hike, slight elevation, looking at landscape view OR walking on trail — completely candid.
Gear: hiking boots, technical jacket, backpack visible — all look used and real, not catalog-new.
Mud on boots acceptable. Gear has worn-in character.
Background: sweeping landscape at f/2.0 — painterly but recognizable. Sky shows atmosphere.`,
  }

  return templates[sceneType] || templates.outdoor_lifestyle
}
