import ReactEChartsCore from 'echarts-for-react/lib/core';
import * as echarts from 'echarts/core';
import { BarChart, CandlestickChart, LineChart } from 'echarts/charts';
import { AriaComponent, DataZoomComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

echarts.use([BarChart, CandlestickChart, LineChart, AriaComponent, DataZoomComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, TooltipComponent, CanvasRenderer]);

export const PALETTE = ['#5549e8', '#0b7068', '#954b26', '#b07d12', '#2f6db3', '#8a3f8f', '#5c6980', '#3f8f5a'];

const axis = (a) => a && (Array.isArray(a) ? a.map(axis) : { ...a, axisLabel: { hideOverlap: true, color: '#526078', fontSize: 12, ...a.axisLabel }, axisLine: { lineStyle: { color: '#c4cbd8' } }, splitLine: { lineStyle: { color: '#e8ecf3' } } });

export default function ChartEngine({ option, height = 300 }) {
  const full = {
    animation: false,
    color: PALETTE,
    textStyle: { fontFamily: 'system-ui, sans-serif', color: '#526078', fontSize: 12 },
    tooltip: { trigger: 'axis', confine: true },
    grid: { left: 12, right: 18, top: 28, bottom: 28, containLabel: true },
    aria: { enabled: true },
    ...option,
    xAxis: axis(option.xAxis),
    yAxis: axis(option.yAxis),
  };
  return <div dir="ltr" aria-hidden="true"><ReactEChartsCore echarts={echarts} option={full} notMerge style={{ height, width: '100%' }} /></div>;
}
