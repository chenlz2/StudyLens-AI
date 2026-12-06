<template>
  <div class="page study-page">
    <div class="page-header">
      <div>
        <h1 class="page-title">{{ course?.name || '智能学习工作台' }}</h1>
        <div class="page-subtitle" v-if="course">
          时长 {{ formatDuration(course.video_duration) }} · 知识片段
          {{ course.chunk_count }}
        </div>
      </div>
      <el-button @click="router.push('/courses')">返回课程中心</el-button>
    </div>

    <el-alert
      v-if="error"
      :title="error"
      type="error"
      show-icon
      :closable="false"
      class="block"
    />

    <el-skeleton v-if="loading" :rows="6" animated />

    <div v-else-if="course" class="workbench">
      <section class="player-pane">
        <div class="video-wrap">
          <video
            ref="videoRef"
            class="video"
            :src="videoUrl"
            controls
            preload="metadata"
          />
        </div>
        <div class="player-meta">
          <StatusTag :status="course.status" />
          <span class="muted mono">{{ course.course_id }}</span>
        </div>
      </section>

      <section class="chat-pane">
        <div class="chat-head">
          <strong>AI 课程问答</strong>
          <span v-if="!canUseQA" class="muted small">
            课程未完成知识库构建，问答暂不可用
          </span>
        </div>

        <el-alert
          v-if="!canUseQA"
          :title="`当前课程状态：${STATUS_TEXT[course.status]}`"
          type="warning"
          show-icon
          :closable="false"
          class="block"
        />

        <div ref="chatBodyRef" class="chat-body">
          <el-empty
            v-if="!turns.length"
            description="针对当前课程提问，回答会附带知识来源"
          />

          <div v-for="(turn, index) in turns" :key="index" class="turn">
            <div class="question">{{ turn.question }}</div>

            <div v-if="turn.loading" class="answer loading">
              <el-icon class="is-loading"><Loading /></el-icon>
              正在检索课程资料并生成回答…
            </div>

            <div v-else-if="turn.error" class="answer error">
              {{ turn.error }}
            </div>

            <template v-else>
              <div
                class="answer markdown-body"
                v-html="renderMarkdown(turn.answer)"
              />
              <SourceList :sources="turn.sources" @seek="seek" />
            </template>
          </div>
        </div>

        <div class="chat-input">
          <el-input
            v-model="question"
            type="textarea"
            :rows="2"
            resize="none"
            maxlength="2000"
            show-word-limit
            placeholder="例如：这个视频讲了什么核心概念？"
            :disabled="!canUseQA || asking"
            @keydown.enter.exact.prevent="submit"
          />
          <div class="chat-actions">
            <span class="muted small">Enter 发送，Shift + Enter 换行</span>
            <el-button
              type="primary"
              :loading="asking"
              :disabled="!canUseQA || asking || !question.trim()"
              @click="submit"
            >
              发送
            </el-button>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { Loading } from '@element-plus/icons-vue'
import StatusTag from '@/components/StatusTag.vue'
import SourceList from '@/components/SourceList.vue'
import { askQuestion, fetchCourse } from '@/api'
import { toErrorMessage } from '@/api/http'
import { STATUS_TEXT, canAsk, formatDuration } from '@/utils/format'
import { renderMarkdown } from '@/utils/markdown'
import type { Course, QASource } from '@/types'

interface Turn {
  question: string
  answer: string
  sources: QASource[]
  loading: boolean
  error: string
}

const route = useRoute()
const router = useRouter()

const course = ref<Course | null>(null)
const loading = ref(false)
const error = ref('')
const videoRef = ref<HTMLVideoElement | null>(null)
const chatBodyRef = ref<HTMLElement | null>(null)

const question = ref('')
const asking = ref(false)
const turns = ref<Turn[]>([])

// 请求序号：切换课程或重新提问时避免旧响应污染页面
let requestSeq = 0
let abortController: AbortController | undefined

const courseId = computed(() => String(route.params.courseId || ''))
const videoUrl = computed(() =>
  course.value ? `/api/courses/${course.value.course_id}/video` : ''
)
const canUseQA = computed(() => (course.value ? canAsk(course.value) : false))

async function loadCourse() {
  // 切换课程时中断旧请求并清空旧对话
  requestSeq += 1
  abortController?.abort()
  turns.value = []
  question.value = ''
  course.value = null
  error.value = ''
  loading.value = true

  try {
    course.value = await fetchCourse(courseId.value)
  } catch (err) {
    error.value = toErrorMessage(err)
  } finally {
    loading.value = false
  }
}

async function submit() {
  if (!course.value || !canUseQA.value || asking.value) return
  const text = question.value.trim()
  if (!text) return

  const turn: Turn = {
    question: text,
    answer: '',
    sources: [],
    loading: true,
    error: ''
  }
  turns.value.push(turn)
  question.value = ''
  asking.value = true
  const seq = ++requestSeq
  abortController = new AbortController()
  scrollToBottom()

  try {
    const result = await askQuestion(
      {
        question: text,
        course_id: course.value.course_id,
        top_k: 5
      },
      abortController.signal
    )
    // 只接受当前课程最新一次请求的结果
    if (seq !== requestSeq) return
    turn.answer = result.answer
    turn.sources = result.sources
  } catch (err) {
    if (seq !== requestSeq) return
    turn.error = toErrorMessage(err)
  } finally {
    if (seq === requestSeq) {
      turn.loading = false
      asking.value = false
      scrollToBottom()
    }
  }
}

// 点击来源时间戳，跳转到视频对应位置
function seek(seconds: number) {
  const video = videoRef.value
  if (!video) return
  video.currentTime = Math.max(0, seconds)
  void video.play().catch(() => {
    // 浏览器可能因自动播放策略拒绝，保留当前帧即可
  })
}

function scrollToBottom() {
  void nextTick(() => {
    const el = chatBodyRef.value
    if (el) el.scrollTop = el.scrollHeight
  })
}

watch(courseId, loadCourse, { immediate: true })

onBeforeUnmount(() => {
  requestSeq += 1
  abortController?.abort()
})
</script>

<style scoped>
.block {
  margin-bottom: 14px;
}

.workbench {
  display: grid;
  grid-template-columns: minmax(0, 3fr) minmax(360px, 2fr);
  gap: 18px;
  align-items: start;
}

.player-pane,
.chat-pane {
  background: var(--sl-card);
  border: 1px solid var(--sl-border);
  border-radius: 14px;
  overflow: hidden;
}

.video-wrap {
  background: #000;
  aspect-ratio: 16 / 9;
}

.video {
  width: 100%;
  height: 100%;
  display: block;
}

.player-meta {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 14px;
  font-size: 12px;
}

.chat-pane {
  display: flex;
  flex-direction: column;
  height: calc(100vh - 150px);
  min-height: 520px;
}

.chat-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 14px 16px;
  border-bottom: 1px solid var(--sl-border);
}

.chat-body {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
}

.turn {
  margin-bottom: 20px;
}

.question {
  margin-left: auto;
  width: fit-content;
  max-width: 85%;
  background: #eff6ff;
  color: #1e3a8a;
  border-radius: 10px;
  padding: 9px 12px;
  font-size: 13px;
  line-height: 1.5;
}

.answer {
  margin-top: 10px;
  font-size: 14px;
  line-height: 1.7;
}

.answer.loading {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--sl-muted);
  font-size: 13px;
}

.answer.error {
  color: #b42318;
  font-size: 13px;
}

.chat-input {
  border-top: 1px solid var(--sl-border);
  padding: 12px 14px;
}

.chat-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 8px;
}

.small {
  font-size: 12px;
}

.mono {
  font-family: Consolas, monospace;
}

.markdown-body :deep(p) {
  margin: 0 0 10px;
}

.markdown-body :deep(ul),
.markdown-body :deep(ol) {
  padding-left: 20px;
  margin: 0 0 10px;
}

.markdown-body :deep(code) {
  background: #f1f5f9;
  border-radius: 4px;
  padding: 1px 5px;
  font-family: Consolas, monospace;
  font-size: 13px;
}

.markdown-body :deep(pre) {
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 8px;
  padding: 12px;
  overflow-x: auto;
}

.markdown-body :deep(pre code) {
  background: transparent;
  color: inherit;
  padding: 0;
}

.markdown-body :deep(blockquote) {
  margin: 0 0 10px;
  padding-left: 12px;
  border-left: 3px solid var(--sl-border);
  color: var(--sl-muted);
}

@media (max-width: 1024px) {
  .workbench {
    grid-template-columns: 1fr;
  }

  .chat-pane {
    height: auto;
    min-height: 420px;
  }

  .chat-body {
    max-height: 460px;
  }
}
</style>
