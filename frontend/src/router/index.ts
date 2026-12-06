import { createRouter, createWebHistory } from 'vue-router'
import MainLayout from '@/layouts/MainLayout.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      component: MainLayout,
      redirect: '/courses',
      children: [
        {
          path: 'courses',
          name: 'courses',
          component: () => import('@/views/CourseCenterView.vue'),
          meta: { title: '课程中心' }
        },
        {
          path: 'courses/:courseId/study',
          name: 'study',
          component: () => import('@/views/StudyView.vue'),
          meta: { title: '智能学习工作台' }
        },
        {
          path: 'upload',
          name: 'upload',
          component: () => import('@/views/UploadView.vue'),
          meta: { title: '上传课程' }
        },
        {
          path: 'tasks',
          name: 'tasks',
          component: () => import('@/views/TaskCenterView.vue'),
          meta: { title: '任务中心' }
        }
      ]
    },
    { path: '/:pathMatch(.*)*', redirect: '/courses' }
  ]
})

router.afterEach((to) => {
  const title = (to.meta.title as string) || 'StudyLens-AI'
  document.title = `${title} · StudyLens-AI`
})

export default router
