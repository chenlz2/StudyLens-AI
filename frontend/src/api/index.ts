import http from './http'
import type {
  Course,
  CourseListResponse,
  ProcessingTask,
  QARequest,
  QAResponse,
  TaskDetail,
  UploadResponse
} from '@/types'

// GET /api/courses
export async function fetchCourses(page = 1, pageSize = 12) {
  const { data } = await http.get<CourseListResponse>('/api/courses', {
    params: { page, page_size: pageSize }
  })
  return data
}

// GET /api/courses/{course_id}
export async function fetchCourse(courseId: string) {
  const { data } = await http.get<Course>(`/api/courses/${courseId}`)
  return data
}

// PATCH /api/courses/{course_id}
export async function renameCourse(courseId: string, name: string) {
  const { data } = await http.patch<Course>(`/api/courses/${courseId}`, { name })
  return data
}

// GET /api/courses/{course_id}/tasks
export async function fetchCourseTasks(courseId: string) {
  const { data } = await http.get<ProcessingTask[]>(
    `/api/courses/${courseId}/tasks`
  )
  return data
}

// POST /api/courses/upload（multipart/form-data）
export async function uploadCourse(
  file: File,
  name: string | undefined,
  onProgress: (percent: number) => void,
  signal?: AbortSignal
) {
  const form = new FormData()
  form.append('file', file)
  if (name && name.trim()) form.append('name', name.trim())

  const { data } = await http.post<UploadResponse>('/api/courses/upload', form, {
    timeout: 30 * 60 * 1000,
    signal,
    onUploadProgress: (event) => {
      if (!event.total) return
      // 只表示浏览器→服务器的文件传输进度，不代表后台处理进度
      onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)))
    }
  })
  return data
}

// GET /api/tasks/{task_id}
export async function fetchTask(taskId: number) {
  const { data } = await http.get<TaskDetail>(`/api/tasks/${taskId}`)
  return data
}

// POST /api/qa/ask
export async function askQuestion(payload: QARequest, signal?: AbortSignal) {
  const { data } = await http.post<QAResponse>('/api/qa/ask', payload, {
    timeout: 120_000,
    signal
  })
  return data
}
