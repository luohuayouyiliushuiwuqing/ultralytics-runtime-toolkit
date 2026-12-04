<script setup lang="ts">
import * as echarts from "echarts";
import { onBeforeUnmount, onMounted, ref, watch } from "vue";

const props = defineProps<{ option: echarts.EChartsOption }>();
const emit = defineEmits<{ nodeclick: [params: unknown] }>();
const el = ref<HTMLDivElement | null>(null);
let chart: echarts.ECharts | null = null;

onMounted(() => {
  if (!el.value) return;
  chart = echarts.init(el.value);
  chart.setOption(props.option);
  chart.on("click", (params) => emit("nodeclick", params));
});
watch(() => props.option, (option) => chart?.setOption(option), { deep: true });
onBeforeUnmount(() => chart?.dispose());
</script>

<template>
  <div ref="el" style="height: 280px" />
</template>
