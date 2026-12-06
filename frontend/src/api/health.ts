import http from './http'
import type { HealthResponse } from '@/types'

// GET /health
export async function fetchHealth() {
  const { data } = await http.get<HealthResponse>('/health')
  return data
}
