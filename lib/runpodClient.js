/**
 * SwipeShot v2 — RunPod AI Generation & Identity Verification Client
 *
 * This client replaces Replicate when you build your custom GPU pipeline.
 * It connects to a RunPod Serverless Endpoint running a custom Python worker.
 *
 * The Python worker on RunPod is expected to:
 * 1. Load the Flux model (Flux.1 dev/schnell) + the user's custom LoRA.
 * 2. Generate the image based on the prompt.
 * 3. Run InsightFace/ArcFace locally to verify the face similarity against the reference photo.
 * 4. Only return the image mathematically matched to the identity.
 */

const RUNPOD_URL = `https://api.runpod.ai/v2/${process.env.RUNPOD_FLUX_ENDPOINT_ID}`
const HEADERS = {
  'Content-Type': 'application/json',
  'Authorization': `Bearer ${process.env.RUNPOD_API_KEY}`,
}

/**
 * generateWithIdentityCheck
 * 
 * Sends the generation request to RunPod and polls until finished.
 * 
 * @param {string} prompt - The assembled scene prompt
 * @param {string} referenceFaceBase64 - The cleanest reference photo of the user's face
 * @param {string} loraId - The ID/URL of the user's trained Flux LoRA
 * @returns {string} base64 of verified generated image
 */
export async function generateWithIdentityCheck(prompt, referenceFaceBase64, loraId) {
  if (!process.env.RUNPOD_API_KEY || !process.env.RUNPOD_FLUX_ENDPOINT_ID) {
    throw new Error('RunPod API keys are missing. Configure them in .env.local')
  }

  // 1. Submit the job payload to your Python worker
  const payload = {
    input: {
      prompt: prompt,
      lora_id: loraId,
      reference_image_base64: referenceFaceBase64,
      similarity_threshold: 0.65,      // Reject images with face match lower than 65%
      num_inference_steps: 25,
      guidance_scale: 3.5,
      width: 832,
      height: 1216,
    }
  }

  const res = await fetch(`${RUNPOD_URL}/run`, {
    method: 'POST',
    headers: HEADERS,
    body: JSON.stringify(payload)
  })

  if (!res.ok) throw new Error(`RunPod submit failed: ${res.statusText}`)
  const { id: jobId } = await res.json()

  // 2. Poll for the job to complete (RunPod is asynchronous)
  let status = 'IN_QUEUE'
  let output = null

  while (status === 'IN_QUEUE' || status === 'IN_PROGRESS') {
    // Wait 3 seconds between polls to avoid rate limiting
    await new Promise(r => setTimeout(r, 3000))

    const pollRes = await fetch(`${RUNPOD_URL}/status/${jobId}`, {
      method: 'GET',
      headers: HEADERS
    })
    
    if (!pollRes.ok) throw new Error(`RunPod poll failed: ${pollRes.statusText}`)
    const pollData = await pollRes.json()

    status = pollData.status
    console.log(`[RunPod Poll] Job ${jobId} | Status: ${status}`)
    
    if (status === 'COMPLETED') {
      output = pollData.output
    } else if (status === 'FAILED') {
      throw new Error('RunPod Generation Failed: ' + (pollData.error || 'Unknown error inside python worker'))
    }
  }

  // 3. Return the base64 output
  // The python script should return { verified_image_base64: "...", similarity_score: 0.78 }
  if (output && output.verified_image_base64) {
    return output.verified_image_base64
  }

  throw new Error('No verified image returned from RunPod')
}
