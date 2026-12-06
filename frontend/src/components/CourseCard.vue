<template>
  <el-card class="course-card" shadow="hover">
    <div class="card-head">
      <h3 class="name" :title="course.name">{{ course.name }}</h3>
      <StatusTag :status="course.status" />
    </div>

    <div class="meta">
      <div class="meta-item">
        <span class="meta-label">视频时长</span>
        <span>{{ formatDuration(course.video_duration) }}</span>
      </div>
      <div class="meta-item">
        <span class="meta-label">知识片段</span>
        <span>{{ course.chunk_count }}</span>
      </div>
      <div class="meta-item">
        <span class="meta-label">更新时间</span>
        <span>{{ formatDateTime(course.updated_at) }}</span>
      </div>
      <div class="meta-item">
        <span class="meta-label">课程 ID</span>
        <span class="mono" :title="course.course_id">{{ course.course_id }}</span>
      </div>
    </div>

    <div class="actions">
      <el-button size="small" @click="$emit('rename', course)">重命名</el-button>
      <el-tooltip
        :disabled="studyEnabled"
        content="课程尚未完成知识库构建，暂不可问答"
        placement="top"
      >
        <span>
          <el-button
            type="primary"
            size="small"
            :disabled="!studyEnabled"
            @click="$emit('study', course)"
          >
            进入学习
          </el-button>
        </span>
      </el-tooltip>
    </div>
  </el-card>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import StatusTag from './StatusTag.vue'
import { canAsk, formatDateTime, formatDuration } from '@/utils/format'
import type { Course } from '@/types'

const props = defineProps<{ course: Course }>()
defineEmits<{
  (e: 'rename', course: Course): void
  (e: 'study', course: Course): void
}>()

const studyEnabled = computed(() => canAsk(props.course))
</script>

<style scoped>
.course-card {
  border-radius: 12px;
}

.card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
}

.name {
  margin: 0;
  font-size: 16px;
  font-weight: 650;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.meta {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px 8px;
  margin: 16px 0;
}

.meta-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 13px;
}

.meta-label {
  color: var(--sl-muted);
  font-size: 12px;
}

.mono {
  font-family: Consolas, monospace;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}
</style>
