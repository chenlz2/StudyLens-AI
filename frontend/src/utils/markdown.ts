import DOMPurify from 'dompurify'
import MarkdownIt from 'markdown-it'

const md = new MarkdownIt({
  html: false,
  linkify: true,
  breaks: true
})

// 渲染 Markdown 后再做 XSS 清洗，模型输出不可信
export function renderMarkdown(content: string): string {
  const raw = md.render(content || '')
  return DOMPurify.sanitize(raw, {
    USE_PROFILES: { html: true },
    FORBID_TAGS: ['style', 'iframe', 'form', 'input'],
    FORBID_ATTR: ['style']
  })
}
