<template>
  <div class="sources">
    <div class="sources-title">知识来源（候选参考资料）</div>
    <div v-if="!sources.length" class="empty">本次回答没有返回来源</div>

    <button
      v-for="(source, index) in sources"
      :key="source.id ?? index"
      type="button"
      class="source-item"
      @click="seek(source)"
    >
      <div class="source-head">
        <span class="source-index">资料{{ index + 1 }}</span>
        <span class="source-time">
          {{ formatDuration(source.start_time) }} - {{ formatDuration(source.end_time) }}
        </span>
        <span v-if="source.score !== null" class="source-score">
          相似度 {{ (source.score * 100).toFixed(1) }}%
        </span>
      </div>
      <p class="source-text">{{ source.text || '（无文本）' }}</p>
      <div class="source-foot">
        <span class="muted">{{ source.source || '未知来源' }}</span>
        <span class="jump">跳转视频</span>
      </div>
    </button>
  </div>
</template>

<script setup lang="ts">
import { formatDuration } from '@/utils/format'
import type { QASource } from '@/types'

const props = defineProps<{ sources: QASource[] }>()
const emit = defineEmits<{ (e: 'seek', seconds: number): void }>()

function seek(source: QASource) {
  if (source.start_time === null) return
  emit('seek', source.start_time)
}

// props 在模板中通过解构式访问会丢失响应性，这里显式引用一次避免误用
void props
</script>

<style scoped>
.sources {
  margin-top: 18px;
}

.sources-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--sl-muted);
  margin-bottom: 8px;
}

.empty {
  font-size: 13px;
  color: var(--sl-muted);
}

.source-item {
  width: 100%;
  text-align: left;
  border: 1px solid var(--sl-border);
  background: #fff;
  border-radius: 10px;
  padding: 10px 12px;
  margin-bottom: 8px;
  cursor: pointer;
  transition: border-color 0.15s, box-shadow 0.15s;
}

.source-item:hover {
  border-color: var(--sl-primary);
  box-shadow: 0 2px 10px rgba(37, 99, 235, 0.12);
}

.source-head {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 12px;
}

.source-index {
  color: var(--sl-primary);
  font-weight: 600;
}

.source-time {
  font-family: Consolas, monospace;
}

.source-score {
  margin-left: auto;
  color: var(--sl-muted);
}

.source-text {
  margin: 8px 0;
  font-size: 13px;
  line-height: 1.55;
  color: #374151;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.source-foot {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
}

.jump {
  color: var(--sl-primary);
}
</style>
