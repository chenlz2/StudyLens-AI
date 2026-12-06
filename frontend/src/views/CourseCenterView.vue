<template>
  <div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">课程中心</h1>
        <div class="page-subtitle">
          共 {{ total }} 门课程 · 已完成知识库构建的课程可直接进入智能学习
        </div>
      </div>
      <el-button type="primary" :icon="UploadFilled" @click="router.push('/upload')">
        上传课程
      </el-button>
    </div>

    <el-alert
      v-if="error"
      :title="error"
      type="error"
      show-icon
      :closable="false"
      class="block"
    />

    <div v-loading="loading" class="content">
      <el-empty
        v-if="!loading && !courses.length"
        description="还没有课程，先上传一个视频开始吧"
      />
      <div v-else class="card-grid">
        <CourseCard
          v-for="course in courses"
          :key="course.course_id"
          :course="course"
          @rename="openRename"
          @study="goStudy"
        />
      </div>
    </div>

    <div v-if="total > pageSize" class="pager">
      <el-pagination
        layout="prev, pager, next, total"
        :total="total"
        :page-size="pageSize"
        :current-page="page"
        background
        @current-change="changePage"
      />
    </div>

    <el-dialog v-model="renameVisible" title="修改课程名称" width="420px">
      <el-input
        v-model="renameValue"
        maxlength="255"
        show-word-limit
        placeholder="请输入课程名称"
        @keyup.enter="submitRename"
      />
      <template #footer>
        <el-button @click="renameVisible = false">取消</el-button>
        <el-button type="primary" :loading="renaming" @click="submitRename">
          保存
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { UploadFilled } from '@element-plus/icons-vue'
import CourseCard from '@/components/CourseCard.vue'
import { fetchCourses, renameCourse } from '@/api'
import { toErrorMessage } from '@/api/http'
import type { Course } from '@/types'

const router = useRouter()

const courses = ref<Course[]>([])
const total = ref(0)
const page = ref(1)
const pageSize = 12
const loading = ref(false)
const error = ref('')

const renameVisible = ref(false)
const renameValue = ref('')
const renaming = ref(false)
const renamingCourse = ref<Course | null>(null)

async function load() {
  loading.value = true
  error.value = ''
  try {
    const data = await fetchCourses(page.value, pageSize)
    courses.value = data.items
    total.value = data.total
  } catch (err) {
    error.value = toErrorMessage(err)
  } finally {
    loading.value = false
  }
}

function changePage(next: number) {
  page.value = next
  load()
}

function openRename(course: Course) {
  renamingCourse.value = course
  renameValue.value = course.name
  renameVisible.value = true
}

async function submitRename() {
  if (renaming.value || !renamingCourse.value) return
  const name = renameValue.value.trim()
  if (!name) {
    ElMessage.warning('课程名称不能为空')
    return
  }

  renaming.value = true
  try {
    const updated = await renameCourse(renamingCourse.value.course_id, name)
    const index = courses.value.findIndex(
      (item) => item.course_id === updated.course_id
    )
    if (index >= 0) courses.value[index] = updated
    renameVisible.value = false
    ElMessage.success('课程名称已更新')
  } catch (err) {
    ElMessage.error(toErrorMessage(err))
  } finally {
    renaming.value = false
  }
}

function goStudy(course: Course) {
  router.push(`/courses/${course.course_id}/study`)
}

onMounted(load)
</script>

<style scoped>
.block {
  margin-bottom: 16px;
}

.content {
  min-height: 200px;
}

.pager {
  display: flex;
  justify-content: center;
  margin-top: 24px;
}
</style>
