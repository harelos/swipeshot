import { createHmac, timingSafeEqual } from 'crypto'
import { access, mkdir, readFile, rm, writeFile } from 'fs/promises'
import { constants as fsConstants } from 'fs'
import path from 'path'
import { railwayConfig } from './railwayConfig.js'

function safeRelativePath(value) {
  const normalized = path.posix.normalize(String(value || '')).replace(/^\/+/, '')
  if (!normalized || normalized.startsWith('..') || normalized.includes('/../')) throw new Error('Invalid private storage path')
  return normalized
}

function signature(payload) {
  return createHmac('sha256', railwayConfig().privateAssetSecret).update(payload).digest('base64url')
}

export async function privateStorageHealthcheck() {
  const storagePath = railwayConfig().storagePath
  await access(storagePath, fsConstants.R_OK | fsConstants.W_OK)
  return true
}

export async function putPrivateObject(bucket, key, buffer) {
  const relative = path.posix.join(bucket, safeRelativePath(key))
  const target = path.join(railwayConfig().storagePath, relative)
  await mkdir(path.dirname(target), { recursive: true })
  await writeFile(target, buffer)
  return relative
}

export async function getPrivateObject(bucket, key) {
  return readFile(path.join(railwayConfig().storagePath, bucket, safeRelativePath(key)))
}

export async function removePrivateObjects(bucket, keys) {
  await Promise.all(keys.filter(Boolean).map(async (key) => rm(path.join(railwayConfig().storagePath, bucket, safeRelativePath(key)), { force: true })))
}

export function createPrivateAssetToken(bucket, key, expiresInSeconds = 3600, variant = 'orig') {
  const expiresAt = Math.floor(Date.now() / 1000) + expiresInSeconds
  const payload = `${bucket}:${safeRelativePath(key)}:${expiresAt}:${variant}`
  return `${Buffer.from(payload).toString('base64url')}.${signature(payload)}`
}

export function verifyPrivateAssetToken(token) {
  const [encoded, supplied] = String(token || '').split('.')
  if (!encoded || !supplied) return null
  let payload
  try { payload = Buffer.from(encoded, 'base64url').toString('utf8') } catch { return null }
  const expected = signature(payload)
  const expectedBuffer = Buffer.from(expected)
  const suppliedBuffer = Buffer.from(supplied)
  if (expectedBuffer.length !== suppliedBuffer.length || !timingSafeEqual(expectedBuffer, suppliedBuffer)) return null
  const [bucket, key, expiresAt, variant = 'orig'] = payload.split(':')
  if (!bucket || !key || Number(expiresAt) < Math.floor(Date.now() / 1000)) return null
  return { bucket, key: safeRelativePath(key), variant }
}
