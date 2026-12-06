<template>
  <el-tag :type="tagType" effect="light" round>{{ label }}</el-tag>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { STATUS_TEXT } from '@/utils/format'
import type { CourseStatus, TaskStatus } from '@/types'

const props = defineProps<{ status: CourseStatus | TaskStatus }>()

const label = computed(() => STATUS_TEXT[props.status] ?? props.status)

const tagType = computed(() => {
  switch (props.status) {
    case 'completed':
      return 'success'
    case 'running':
      return 'primary'
    case 'pending':
      return 'info'
    case 'partial':
      return 'warning'
    case 'failed':
      return 'danger'
    default:
      return 'info'
  }
})
</script>
