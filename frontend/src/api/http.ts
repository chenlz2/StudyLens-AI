import axios, { AxiosError } from 'axios'

// 统一 axios 实例：开发环境由 Vite Proxy 转发到 127.0.0.1:8000
const http = axios.create({
  baseURL: '/',
  timeout: 30_000
})

interface ApiErrorDetail {
  msg?: string
  loc?: (string | number)[]
}

// 把后端 detail（字符串或 422 数组）转成可直接展示的中文提示
export function toErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosError = error as AxiosError<{ detail?: string | ApiErrorDetail[] }>
    const status = axiosError.response?.status
    const detail = axiosError.response?.data?.detail

    if (Array.isArray(detail)) {
      return detail
        .map((item) => item.msg || '参数校验失败')
        .join('；')
    }
    if (typeof detail === 'string' && detail.trim()) {
      return detail
    }
    if (status === 422) return '请求参数校验失败，请检查输入内容'
    if (status === 429) return '处理队列已满，请稍后再上传'
    if (status === 503) return '服务暂时不可用，请稍后重试'
    if (status === 404) return '请求的资源不存在'
    if (!axiosError.response) return '无法连接后端服务，请确认 FastAPI 已启动'
    return `请求失败（HTTP ${status ?? '未知'}）`
  }
  if (error instanceof Error) return error.message
  return '未知错误'
}

export default http
