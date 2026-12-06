<template>
  <div class="page upload-page">
    <div class="page-header">
      <div>
        <h1 class="page-title">上传课程</h1>
        <div class="page-subtitle">
          上传视频后会自动完成音频提取、语音识别与向量入库
        </div>
      </div>
    </div>

    <el-card shadow="never" class="panel">
      <el-upload
        drag
        :auto-upload="false"
        :show-file-list="false"
        :limit="1"
        accept=".mp4,.mkv,.avi,.mov,.flv,.webm,.m4v"
        :on-change="handleFileChange"
        :disabled="uploading"
      >
        <el-icon class="upload-icon"><UploadFilled /></el-icon>
        <div class="el-upload__text">拖拽视频到此处，或 <em>点击选择</em></div>
        <template #tip>
          <div class="el-upload__tip">
            支持 mp4 / mkv / avi / mov / flv / webm / m4v，单个文件不超过 {{ maxSizeMb }} MB
          </div>
        </template>
      </el-upload>

      <div v-if="selectedFile" class="selected">
        <div class="selected-name">{{ selectedFile.name }}</div>
        <div class="muted">{{ (selectedFile.size / 1024 / 1024).toFixed(2) }} MB</div>
      </div>

      <div class="form-row">
        <el-input
          v-model="courseName"
          placeholder="课程名称（可选，默认使用文件名）"
          maxlength="255"
          clearable
          :disabled="uploading"
        />
        <el-button
          type="primary"
          :loading="uploading"
          :disabled="!selectedFile || uploading"
          @click="startUpload"
        >
          {{ uploading ? '上传中…' : '开始上传' }}
        </el-button>
      </div>

      <el-alert
        v-if="errorMessage"
        :title="errorMessage"
        type="error"
        show-icon
        :closable="false"
        class="block"
      />
    </el-card>

    <el-card v-if="uploadPercent > 0 || result" shadow="never" class="panel">
      <div class="section-title">文件上传进度</div>
      <el-progress
        :percentage="uploadPercent"
        :status="uploadPercent === 100 ? 'success' : undefined"
      />
      <div class="muted hint">
        该进度仅表示浏览器到服务器的文件传输，不代表后台处理进度
      </div>

      <template v-if="result">
        <el-divider />
        <div class="section-title">后台处理</div>
        <div class="task-meta">
          <span>课程 ID：<code>{{ result.course_id }}</code></span>
          <span>任务 ID：{{ result.task_id }}</span>
          <StatusTag v-if="task" :status="task.status" />
        </div>

        <div class="stage-row">
          <span class="muted">当前阶段</span>
          <span>{{ stageText(task?.stage ?? null) }}</span>
          <el-tag v-if="polling" size="small" type="info">轮询中</el-tag>
        </div>

        <el-alert
          v-if="task?.error"
          :title="task.error"
          type="error"
          show-icon
          :closable="false"
          class="block"
        />

        <div v-if="task?.status === 'completed'" class="done-actions">
          <el-button type="primary" @click="openStudy">进入学习</el-button>
        </div>
      </template>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { onBeforeUnmount, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import type { UploadFile } from 'element-plus'
import { UploadFilled } from '@element-plus/icons-vue'
import StatusTag from '@/components/StatusTag.vue'
import { fetchTask, uploadCourse } from '@/api'
import { toErrorMessage } from '@/api/http'
import { stageText } from '@/utils/format'
import type { TaskDetail, UploadResponse } from '@/types'

const router = useRouter()

const ALLOWED_EXTENSIONS = ['.mp4', '.mkv', '.avi', '.mov', '.flv', '.webm', '.m4v']
const maxSizeMb = 500

const selectedFile = ref<File | null>(null)
const courseName = ref('')
const uploading = ref(false)
const uploadPercent = ref(0)
const errorMessage = ref('')
const result = ref<UploadResponse | null>(null)
const task = ref<TaskDetail | null>(null)
const polling = ref(false)

let pollTimer: number | undefined
let uploadAbort: AbortController | undefined

// 选择文件时先做前端格式与大小校验
function handleFileChange(uploadFile: UploadFile) {
  const raw = uploadFile.raw
  if (!raw) return

  const lower = raw.name.toLowerCase()
  if (!ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    ElMessage.error('不支持的视频格式')
    selectedFile.value = null
    return
  }
  if (raw.size > maxSizeMb * 1024 * 1024) {
    ElMessage.error(`文件超过 ${maxSizeMb} MB 限制`)
    selectedFile.value = null
    return
  }
  if (raw.size === 0) {
    ElMessage.error('文件为空')
    selectedFile.value = null
    return
  }

  selectedFile.value = raw
  errorMessage.value = ''
}

async function startUpload() {
  if (uploading.value || !selectedFile.value) return
  uploading.value = true
  uploadPercent.value = 0
  errorMessage.value = ''
  result.value = null
  task.value = null
  polling.value = false
  stopPolling()

  uploadAbort = new AbortController()
  try {
    const data = await uploadCourse(
      selectedFile.value,
      courseName.value,
      (percent) => {
        uploadPercent.value = percent
      },
      uploadAbort.signal
    )
    result.value = data
    ElMessage.success('上传成功，后台处理已开始')
    startPolling(data.task_id)
  } catch (err) {
    errorMessage.value = toErrorMessage(err)
  } finally {
    uploading.value = false
  }
}

// 轮询真实任务状态，不使用伪造百分比
function startPolling(taskId: number) {
  polling.value = true
  const tick = async () => {
    try {
      task.value = await fetchTask(taskId)
      if (task.value.status === 'completed' || task.value.status === 'failed' || task.value.status === 'partial') {
        polling.value = false
        stopPolling()
      }
    } catch (err) {
      errorMessage.value = toErrorMessage(err)
      polling.value = false
      stopPolling()
    }
  }
  void tick()
  pollTimer = window.setInterval(tick, 3000)
}

function stopPolling() {
  if (pollTimer !== undefined) {
    window.clearInterval(pollTimer)
    pollTimer = undefined
  }
}

function openStudy() {
  if (result.value) router.push(`/courses/${result.value.course_id}/study`)
}

onBeforeUnmount(() => {
  stopPolling()
  uploadAbort?.abort()
})
</script>

<style scoped>
.upload-page {
  max-width: 900px;
}

.panel {
  border-radius: 12px;
  margin-bottom: 18px;
}

.upload-icon {
  font-size: 42px;
  color: var(--sl-primary);
  margin-bottom: 6px;
}

.selected {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-top: 16px;
  padding: 10px 12px;
  border: 1px solid var(--sl-border);
  border-radius: 8px;
  font-size: 13px;
}

.selected-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.form-row {
  display: flex;
  gap: 12px;
  margin-top: 16px;
}

.form-row .el-input {
  flex: 1;
}

.section-title {
  font-weight: 600;
  margin-bottom: 10px;
}

.hint {
  font-size: 12px;
  margin-top: 6px;
}

.task-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 16px;
  font-size: 13px;
}

.stage-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 12px 0;
  font-size: 13px;
}

.block {
  margin-top: 12px;
}

.done-actions {
  margin-top: 14px;
}

code {
  font-family: Consolas, monospace;
}
</style>
