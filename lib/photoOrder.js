/**
 * Recommended photo order for a dating profile (a rule, not a model):
 * 1. a clear, warm solo photo first (golden hour or coffee/city)
 * 2. then the most different vibes, one of each, so the first 6 show range
 * 3. social photos never first; repeats of a vibe go last.
 */
const LEAD = ['golden_hour', 'coffee_city', 'smart_evening', 'travel', 'creative_studio', 'fitness', 'beach', 'friends_social']

export function recommendedOrder(photos) {
  const pool = [...photos].sort((a, b) => String(a.created_at).localeCompare(String(b.created_at)))
  const byVibe = new Map()
  for (const p of pool) {
    const key = p.vibe || 'other'
    if (!byVibe.has(key)) byVibe.set(key, [])
    byVibe.get(key).push(p)
  }
  const order = []
  for (const vibe of LEAD) {
    const list = byVibe.get(vibe)
    if (list?.length) order.push(list.shift().id)
  }
  if (order.length && pool.find((p) => p.id === order[0])?.vibe === 'friends_social') order.push(order.shift())
  for (const vibe of LEAD) for (const p of byVibe.get(vibe) || []) order.push(p.id)
  for (const p of byVibe.get('other') || []) order.push(p.id)
  return order
}
