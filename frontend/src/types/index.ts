// 与后端 Pydantic 模型一一对应的类型定义，字段不额外猜测
export type CourseStatus = 'pending' | 'running' | 'completed' | 'failed' | 'partial'
export type TaskStatus = CourseStatus

export interface Course {
  id: number
  course_id: string
  name: string
  video_path: string
  video_duration: number | null
  status: CourseStatus
  chunk_count: number
  created_at: string
  updated_at: string
}

export interface CourseListResponse {
  items: Course[]
  total: number
  page: number
  page_size: number
}

export interface ProcessingTask {
  id: number
  status: TaskStatus
  stage: string | null
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface TaskDetail extends ProcessingTask {
  course_id: string
}

export interface QARequest {
  question: string
  course_id: string
  top_k?: number
}

export interface QASource {
  // 后端已把 Milvus INT64 主键转成字符串，前端保持 string
  id: string | null
  course_id: string | null
  text: string | null
  score: number | null
  // 分数类型：cosine / bm25 / rrf，score 必须结合它解读
  score_type?: string | null
  // hybrid_rerank 模式下的重排分数（原始召回分仍在 score）
  rerank_score?: number | null
  source: string | null
  start_time: number | null
  end_time: number | null
}

export interface QAResponse {
  question: string
  answer: string
  course_id: string
  // 本次实际使用的检索模式：dense / bm25 / hybrid / hybrid_rerank
  retrieval_mode?: string | null
  sources: QASource[]
}

export interface UploadResponse {
  course_id: string
  task_id: number
  status: TaskStatus
}

export interface HealthResponse {
  status: string
  name: string
  version: string
}
