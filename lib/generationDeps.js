import { generateImage, upscaleImage } from './replicateClient.js'
import { moderateImage } from './imageModeration.js'
import { extractPhysicalProfile } from './identityExtract.js'
import { getPrivateObject } from './privateStorage.js'
import { toWebp } from './assetVariants.js'

export function liveGenerationDeps(extra = {}) {
  return {
    generateImage,
    upscaleImage,
    moderateImage,
    extractIdentity: extractPhysicalProfile,
    readReference: (key) => getPrivateObject('reference-photos', key).catch(() => null),
    toWebp,
    ...extra,
  }
}
