import type { CourseStatus, TaskStatus } from '@/types'

// 秒 → mm:ss / hh:mm:ss
export function formatDuration(seconds: number | null): string {
  if (seconds === null || Number.isNaN(seconds)) return '—'
  const total = Math.max(0, Math.round(seconds))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  const pad = (n: number) => String(n).padStart(2, '0')
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`
}

// 时间戳 → 本地时间
export function formatDateTime(value: string | null): string {
  if (!value) return '—'
  // 后端存的是 UTC（无时区后缀），补 Z 后按本地时区展示
  const normalized = value.includes('T') ? value : value.replace(' ', 'T') + 'Z'
  const date = new Date(normalized)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString('zh-CN', { hour12: false })
}

export const STATUS_TEXT: Record<CourseStatus | TaskStatus, string> = {
  pending: '等待中',
  running: '处理中',
  completed: '已完成',
  failed: '失败',
  partial: '部分完成'
}

export const STAGE_TEXT: Record<string, string> = {
  queued: '排队中',
  metadata: '解析元数据',
  audio: '提取音频',
  transcribe: '语音识别',
  ingest: '向量入库',
  validate: '校验课程',
  done: '已完成',
  unknown: '未知阶段'
}

export function stageText(stage: string | null): string {
  if (!stage) return '—'
  return STAGE_TEXT[stage] ?? stage
}

// 只有完成向量入库的课程才允许问答
export function canAsk(course: { status: string; chunk_count: number }): boolean {
  return course.status === 'completed' && course.chunk_count > 0
}
