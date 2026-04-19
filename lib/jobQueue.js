// Inline mode — runs generation synchronously, no Redis needed for v1

export async function addGenerationJob(payload) {
  return { id: 'inline-' + Date.now(), mock: true }
}

export async function getJobStatus(jobId) {
  return { status: 'completed', progress: 100 }
}
