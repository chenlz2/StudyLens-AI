<template>
  <div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">任务中心</h1>
        <div class="page-subtitle">
          汇总所有课程的处理任务，处理中的任务会自动刷新
        </div>
      </div>
      <el-button :loading="loading" @click="loadAll">刷新</el-button>
    </div>

    <el-alert
      v-if="error"
      :title="error"
      type="error"
      show-icon
      :closable="false"
      class="block"
    />

    <el-card shadow="never" class="panel">
      <el-table v-loading="loading" :data="rows" empty-text="暂无任务记录">
        <el-table-column label="课程" min-width="180">
          <template #default="{ row }">
            <div class="course-name">{{ row.courseName }}</div>
            <div class="muted mono">{{ row.courseId }}</div>
          </template>
        </el-table-column>
        <el-table-column label="任务 ID" prop="task.id" width="90" />
        <el-table-column label="状态" width="110">
          <template #default="{ row }">
            <StatusTag :status="row.task.status" />
          </template>
        </el-table-column>
        <el-table-column label="阶段" width="130">
          <template #default="{ row }">
            {{ stageText(row.task.stage) }}
          </template>
        </el-table-column>
        <el-table-column label="错误信息" min-width="200">
          <template #default="{ row }">
            <el-tooltip
              v-if="row.task.error"
              :content="row.task.error"
              placement="top"
            >
              <span class="error-text">{{ row.task.error }}</span>
            </el-tooltip>
            <span v-else class="muted">—</span>
          </template>
        </el-table-column>
        <el-table-column label="创建时间" width="170">
          <template #default="{ row }">
            {{ formatDateTime(row.task.created_at) }}
          </template>
        </el-table-column>
        <el-table-column label="结束时间" width="170">
          <template #default="{ row }">
            {{ formatDateTime(row.task.finished_at) }}
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import StatusTag from '@/components/StatusTag.vue'
import { fetchCourseTasks, fetchCourses } from '@/api'
import { toErrorMessage } from '@/api/http'
import { formatDateTime, stageText } from '@/utils/format'
import type { Course, ProcessingTask } from '@/types'

interface TaskRow {
  courseName: string
  courseId: string
  task: ProcessingTask
}

const rows = ref<TaskRow[]>([])
const loading = ref(false)
const error = ref('')
let timer: number | undefined

const hasActiveTask = computed(() =>
  rows.value.some(
    (row) => row.task.status === 'pending' || row.task.status === 'running'
  )
)

async function loadAll() {
  loading.value = true
  error.value = ''
  try {
    // 后端没有全局任务接口，按课程逐个查询后合并（MVP 课程数量有限）
    const coursePage = await fetchCourses(1, 100)
    const courses: Course[] = coursePage.items
    const taskLists = await Promise.all(
      courses.map(async (course) => {
        const tasks = await fetchCourseTasks(course.course_id)
        return tasks.map((task) => ({
          courseName: course.name,
          courseId: course.course_id,
          task
        }))
      })
    )
    rows.value = taskLists
      .flat()
      .sort((a, b) => b.task.created_at.localeCompare(a.task.created_at))
  } catch (err) {
    error.value = toErrorMessage(err)
  } finally {
    loading.value = false
    schedulePoll()
  }
}

// 仅当存在 pending/running 任务时轮询
function schedulePoll() {
  stopPoll()
  if (!hasActiveTask.value) return
  timer = window.setInterval(() => {
    void loadAll()
  }, 5000)
}

function stopPoll() {
  if (timer !== undefined) {
    window.clearInterval(timer)
    timer = undefined
  }
}

onMounted(loadAll)
onBeforeUnmount(stopPoll)
</script>

<style scoped>
.panel {
  border-radius: 12px;
}

.block {
  margin-bottom: 16px;
}

.course-name {
  font-weight: 600;
  font-size: 13px;
}

.mono {
  font-family: Consolas, monospace;
  font-size: 12px;
}

.error-text {
  color: #b42318;
  font-size: 12px;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
</style>
