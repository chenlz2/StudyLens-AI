# StudyLens-AI 前端

基于 Vue3 + TypeScript + Vite + Element Plus 的课程学习平台前端。

## 环境要求

- Node.js 18+（本项目使用 Node 24 验证）
- 后端 FastAPI 运行在 `http://127.0.0.1:8000`

## 安装与启动

```powershell
cd frontend
npm install
npm run dev
```

访问 `http://127.0.0.1:5173`。

开发服务器会把 `/api` 与 `/health` 代理到 `http://127.0.0.1:8000`，无需额外配置跨域。

## 构建

```powershell
npm run typecheck   # TypeScript 类型检查
npm run build       # 类型检查 + 生产构建，产物在 dist/
npm run preview     # 本地预览构建产物
```

## 页面

| 路由 | 页面 | 说明 |
|---|---|---|
| `/courses` | 课程中心 | 真实课程列表、分页、改名、进入学习 |
| `/courses/:courseId/study` | 智能学习工作台 | 左视频右问答，来源时间戳可跳转 |
| `/upload` | 上传课程 | 拖拽上传、真实上传进度、后台阶段轮询 |
| `/tasks` | 任务中心 | 汇总各课程处理任务，自动刷新 |

## 目录结构

```
src/
  api/         axios 实例与接口封装
  components/  状态标签、课程卡片、来源列表
  layouts/     侧边栏布局
  router/      路由
  types/       与后端 Pydantic 模型对应的类型
  utils/       格式化与 Markdown 渲染
  views/       页面
```

## 说明

- 问答来源 `id` 按字符串处理，避免 JavaScript 大整数精度丢失。
- Markdown 回答使用 markdown-it 渲染后经 DOMPurify 清洗，防止 XSS。
- 上传进度仅表示文件传输；后台处理进度展示真实任务阶段，不伪造百分比。
- 仅 `completed` 且 `chunk_count > 0` 的课程允许问答。
