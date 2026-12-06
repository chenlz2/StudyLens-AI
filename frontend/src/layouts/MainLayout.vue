<template>
  <div class="layout">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-mark">SL</div>
        <div class="brand-text">
          <strong>StudyLens-AI</strong>
          <span>智能课程学习平台</span>
        </div>
      </div>

      <el-menu
        class="nav"
        :default-active="activePath"
        router
        background-color="transparent"
        text-color="#cbd5e1"
        active-text-color="#ffffff"
      >
        <el-menu-item index="/courses">
          <el-icon><Collection /></el-icon>
          <span>课程中心</span>
        </el-menu-item>
        <el-menu-item index="/tasks">
          <el-icon><List /></el-icon>
          <span>任务中心</span>
        </el-menu-item>
        <el-menu-item index="/upload">
          <el-icon><UploadFilled /></el-icon>
          <span>上传课程</span>
        </el-menu-item>
      </el-menu>

      <div class="backend-state">
        <span class="dot" :class="{ online: online, offline: !online }" />
        <span v-if="online">后端正常 · v{{ version }}</span>
        <span v-else>后端未连接</span>
      </div>
    </aside>

    <main class="main">
      <router-view />
    </main>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { Collection, List, UploadFilled } from '@element-plus/icons-vue'
import { fetchHealth } from '@/api/health'

const route = useRoute()
const online = ref(false)
const version = ref('')

// 侧边栏高亮：学习页归属课程中心
const activePath = computed(() => {
  if (route.path.startsWith('/courses')) return '/courses'
  return route.path
})

onMounted(async () => {
  try {
    const health = await fetchHealth()
    online.value = health.status === 'ok'
    version.value = health.version
  } catch {
    online.value = false
  }
})
</script>

<style scoped>
.layout {
  display: flex;
  min-height: 100vh;
}

.sidebar {
  width: 228px;
  flex: 0 0 228px;
  background: var(--sl-sidebar);
  color: #e2e8f0;
  display: flex;
  flex-direction: column;
  padding: 20px 14px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 8px 20px;
}

.brand-mark {
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: linear-gradient(135deg, #2563eb, #7c3aed);
  display: grid;
  place-items: center;
  font-weight: 800;
  color: #fff;
  letter-spacing: 0.5px;
}

.brand-text {
  display: flex;
  flex-direction: column;
  line-height: 1.3;
}

.brand-text strong {
  font-size: 15px;
  color: #fff;
}

.brand-text span {
  font-size: 11px;
  color: #94a3b8;
}

.nav {
  border-right: none;
  flex: 1;
}

.nav :deep(.el-menu-item) {
  border-radius: 8px;
  margin-bottom: 4px;
}

.nav :deep(.el-menu-item.is-active) {
  background: var(--sl-sidebar-active);
}

.backend-state {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: #94a3b8;
  padding: 10px 8px 2px;
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}

.dot.online {
  background: #22c55e;
}

.dot.offline {
  background: #ef4444;
}

.main {
  flex: 1;
  min-width: 0;
}

@media (max-width: 900px) {
  .layout {
    flex-direction: column;
  }

  .sidebar {
    width: 100%;
    flex: none;
    padding: 12px;
  }

  .brand {
    padding-bottom: 10px;
  }

  .nav {
    display: flex;
  }

  .nav :deep(.el-menu-item) {
    flex: 1;
    justify-content: center;
  }
}
</style>
