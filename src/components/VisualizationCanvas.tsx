import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Plus, RotateCcw } from 'lucide-react';
import type { Dataset, PointEvaluation, TrainingResult } from '../ml/types';

export type CanvasInteractionMode = 'probe' | 'add_class0' | 'add_class1';

interface VisualizationCanvasProps {
  dataset: Dataset;
  result: TrainingResult;
  probeFeatures: Record<string, number>;
  interactionMode: CanvasInteractionMode;
  onModeChange: (mode: CanvasInteractionMode) => void;
  onProbeSelect: (xVal: number, yVal: number) => void;
  onAddPoint: (xVal: number, yVal: number, target: number) => void;
  onResetCustomPoints: () => void;
  showResiduals: boolean;
  onToggleResiduals: () => void;
}

export const VisualizationCanvas: React.FC<VisualizationCanvasProps> = ({
  dataset,
  result,
  probeFeatures,
  interactionMode,
  onModeChange,
  onProbeSelect,
  onAddPoint,
  onResetCustomPoints,
  showResiduals,
  onToggleResiduals,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoveredEval, setHoveredEval] = useState<PointEvaluation | null>(null);
  const [hoverPixel, setHoverPixel] = useState<{ x: number; y: number } | null>(null);

  const isClassification = dataset.task === 'classification';
  const customCount = dataset.points.filter((p) => p.isCustom).length;

  const bounds = useMemo(() => {
    if (result.decisionGrid) {
      return {
        xMin: result.decisionGrid.xMin,
        xMax: result.decisionGrid.xMax,
        yMin: result.decisionGrid.yMin,
        yMax: result.decisionGrid.yMax,
      };
    }
    const xs = dataset.points.map((p) => p.features[result.xFeature] ?? 0);
    const ys = dataset.points.map((p) => p.target);
    const rXMin = Math.min(...xs);
    const rXMax = Math.max(...xs);
    const xPad = Math.max(0.25, (rXMax - rXMin) * 0.1);
    const rYMin = Math.min(...ys);
    const rYMax = Math.max(...ys);
    const yPad = Math.max(0.25, (rYMax - rYMin) * 0.12);
    return {
      xMin: rXMin - xPad,
      xMax: rXMax + xPad,
      yMin: rYMin - yPad,
      yMax: rYMax + yPad,
    };
  }, [dataset.points, result.decisionGrid, result.xFeature]);

  // Canvas dimensions & padding
  const width = 680;
  const height = 430;
  const pad = { top: 20, right: 24, bottom: 44, left: 58 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const toPixelX = (xVal: number) =>
    pad.left + ((xVal - bounds.xMin) / Math.max(1e-8, bounds.xMax - bounds.xMin)) * plotW;

  const toPixelY = (yVal: number) =>
    pad.top + (1 - (yVal - bounds.yMin) / Math.max(1e-8, bounds.yMax - bounds.yMin)) * plotH;

  const toDataCoords = (px: number, py: number) => {
    const xRatio = Math.max(0, Math.min(1, (px - pad.left) / plotW));
    const yRatio = Math.max(0, Math.min(1, 1 - (py - pad.top) / plotH));
    return {
      xVal: bounds.xMin + xRatio * (bounds.xMax - bounds.xMin),
      yVal: bounds.yMin + yRatio * (bounds.yMax - bounds.yMin),
    };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    // 1. Plot background
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(pad.left, pad.top, plotW, plotH);

    // 2. Decision Boundary Heatmap (Classification)
    if (isClassification && result.decisionGrid) {
      const { resolution, values } = result.decisionGrid;
      const cellW = plotW / (resolution - 1);
      const cellH = plotH / (resolution - 1);

      for (let r = 0; r < resolution; r++) {
        for (let c = 0; c < resolution; c++) {
          const prob = values[r * resolution + c];
          const px = pad.left + c * cellW - cellW / 2;
          const py = pad.top + r * cellH - cellH / 2;

          // Interpolate Amber (#D97706) <-> Neutral (#FFFFFF) <-> Azure (#0284C7)
          if (prob >= 0.5) {
            const alpha = Math.min(0.32, (prob - 0.5) * 2 * 0.32);
            ctx.fillStyle = `rgba(2, 132, 199, ${alpha.toFixed(3)})`;
          } else {
            const alpha = Math.min(0.32, (0.5 - prob) * 2 * 0.32);
            ctx.fillStyle = `rgba(217, 119, 6, ${alpha.toFixed(3)})`;
          }
          ctx.fillRect(
            Math.max(pad.left, px),
            Math.max(pad.top, py),
            Math.min(cellW + 1, pad.left + plotW - Math.max(pad.left, px)),
            Math.min(cellH + 1, pad.top + plotH - Math.max(pad.top, py))
          );
        }
      }

      // Draw crisp 0.5 decision boundary contour cells
      ctx.fillStyle = '#0F172A';
      for (let r = 0; r < resolution - 1; r++) {
        for (let c = 0; c < resolution - 1; c++) {
          const p00 = values[r * resolution + c] - 0.5;
          const p10 = values[r * resolution + (c + 1)] - 0.5;
          const p01 = values[(r + 1) * resolution + c] - 0.5;
          if ((p00 >= 0) !== (p10 >= 0) || (p00 >= 0) !== (p01 >= 0)) {
            const cx = pad.left + c * cellW;
            const cy = pad.top + r * cellH;
            ctx.fillRect(cx - 1, cy - 1, 2.2, 2.2);
          }
        }
      }
    }

    // 3. Subtle coordinate grid lines
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.08)';
    ctx.lineWidth = 1;
    const ticks = 5;
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#64748B';

    for (let i = 0; i <= ticks; i++) {
      const gx = pad.left + (i / ticks) * plotW;
      ctx.beginPath();
      ctx.moveTo(gx, pad.top);
      ctx.lineTo(gx, pad.top + plotH);
      ctx.stroke();

      const xLabel = (bounds.xMin + (i / ticks) * (bounds.xMax - bounds.xMin)).toFixed(1);
      ctx.textAlign = 'center';
      ctx.fillText(xLabel, gx, pad.top + plotH + 18);

      const gy = pad.top + (i / ticks) * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, gy);
      ctx.lineTo(pad.left + plotW, gy);
      ctx.stroke();

      const yLabel = (bounds.yMax - (i / ticks) * (bounds.yMax - bounds.yMin)).toFixed(1);
      ctx.textAlign = 'right';
      ctx.fillText(yLabel, pad.left - 8, gy + 4);
    }

    // Plot border
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    // 4. Regression curve & optional residual stems
    if (!isClassification && result.regressionCurve && result.regressionCurve.length > 1) {
      if (showResiduals) {
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = 'rgba(220, 38, 38, 0.55)';
        ctx.lineWidth = 1.2;
        for (const ev of result.pointEvaluations) {
          if (ev.split !== 'test') continue;
          const xVal = ev.point.features[result.xFeature] ?? 0;
          const px = toPixelX(xVal);
          const pyTrue = toPixelY(ev.point.target);
          const pyPred = toPixelY(ev.predicted);
          ctx.beginPath();
          ctx.moveTo(px, pyTrue);
          ctx.lineTo(px, pyPred);
          ctx.stroke();
        }
        ctx.restore();
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.left, pad.top, plotW, plotH);
      ctx.clip();

      ctx.strokeStyle = '#0284C7';
      ctx.lineWidth = 2.75;
      ctx.beginPath();
      result.regressionCurve.forEach((pt, idx) => {
        const px = toPixelX(pt.x);
        const py = toPixelY(pt.yPred);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // 5. Data points (Dual-coded: shape + color + fill for train/test)
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    for (const ev of result.pointEvaluations) {
      const xVal = ev.point.features[result.xFeature] ?? 0;
      const yVal = isClassification ? (ev.point.features[result.yFeature] ?? 0) : ev.point.target;
      const px = toPixelX(xVal);
      const py = toPixelY(yVal);
      const isTrain = ev.split === 'train';

      if (isClassification) {
        const isClass1 = ev.point.target >= 0.5;
        const baseColor = isClass1 ? '#0284C7' : '#D97706';
        ctx.strokeStyle = ev.correct === false ? '#DC2626' : '#FFFFFF';
        ctx.lineWidth = ev.correct === false ? 2 : 1.5;

        if (isClass1) {
          // Diamond shape for Class 1
          const r = isTrain ? 5 : 5.5;
          ctx.beginPath();
          ctx.moveTo(px, py - r);
          ctx.lineTo(px + r, py);
          ctx.lineTo(px, py + r);
          ctx.lineTo(px - r, py);
          ctx.closePath();
          if (isTrain) {
            ctx.fillStyle = baseColor;
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = '#FFFFFF';
            ctx.fill();
            ctx.strokeStyle = baseColor;
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        } else {
          // Circle shape for Class 0
          const r = isTrain ? 4.4 : 4.8;
          ctx.beginPath();
          ctx.arc(px, py, r, 0, Math.PI * 2);
          if (isTrain) {
            ctx.fillStyle = baseColor;
            ctx.fill();
            ctx.stroke();
          } else {
            ctx.fillStyle = '#FFFFFF';
            ctx.fill();
            ctx.strokeStyle = baseColor;
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        }
      } else {
        // Regression scatter point
        const r = isTrain ? 4.2 : 4.8;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        if (isTrain) {
          ctx.fillStyle = '#334155';
          ctx.fill();
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.2;
          ctx.stroke();
        } else {
          ctx.fillStyle = '#FFFFFF';
          ctx.fill();
          ctx.strokeStyle = '#D97706';
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }
    }

    // 6. Active Probe Point Marker
    const probeX = probeFeatures[result.xFeature];
    const probeY = isClassification
      ? probeFeatures[result.yFeature]
      : result.predictPoint(probeFeatures).predictedValue;

    if (Number.isFinite(probeX) && Number.isFinite(probeY)) {
      const ppx = toPixelX(probeX);
      const ppy = toPixelY(probeY);
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(ppx - 10, ppy);
      ctx.lineTo(ppx + 10, ppy);
      ctx.moveTo(ppx, ppy - 10);
      ctx.lineTo(ppx, ppy + 10);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(ppx, ppy, 6, 0, Math.PI * 2);
      ctx.fillStyle = '#0F172A';
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    ctx.restore();
  }, [bounds, isClassification, probeFeatures, result, showResiduals]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = width / rect.width;
    const scaleY = height / rect.height;
    const px = (e.clientX - rect.left) * scaleX;
    const py = (e.clientY - rect.top) * scaleY;

    if (px < pad.left || px > pad.left + plotW || py < pad.top || py > pad.top + plotH) return;
    const { xVal, yVal } = toDataCoords(px, py);

    if (interactionMode === 'probe') {
      onProbeSelect(xVal, yVal);
    } else if (interactionMode === 'add_class0') {
      onAddPoint(xVal, yVal, isClassification ? 0 : yVal);
    } else if (interactionMode === 'add_class1') {
      onAddPoint(xVal, yVal, isClassification ? 1 : yVal);
    }
  };

  const handleCanvasMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = width / rect.width;
    const scaleY = height / rect.height;
    const px = (e.clientX - rect.left) * scaleX;
    const py = (e.clientY - rect.top) * scaleY;

    let closest: PointEvaluation | null = null;
    let bestDist = 14;
    for (const ev of result.pointEvaluations) {
      const xVal = ev.point.features[result.xFeature] ?? 0;
      const yVal = isClassification ? (ev.point.features[result.yFeature] ?? 0) : ev.point.target;
      const dx = toPixelX(xVal) - px;
      const dy = toPixelY(yVal) - py;
      const d = Math.hypot(dx, dy);
      if (d < bestDist) {
        bestDist = d;
        closest = ev;
      }
    }

    setHoveredEval(closest);
    setHoverPixel(closest ? { x: e.clientX - rect.left, y: e.clientY - rect.top } : null);
  };

  const xAxisTitle = dataset.featureLabels[result.xFeature] ?? result.xFeature;
  const yAxisTitle = isClassification
    ? dataset.featureLabels[result.yFeature] ?? result.yFeature
    : dataset.targetLabel;

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
      {/* Canvas Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-1 p-1 bg-[#F1F5F9] rounded-lg">
          <button
            type="button"
            onClick={() => onModeChange('probe')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              interactionMode === 'probe'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" aria-hidden="true" />
            <span>點選探針預測</span>
          </button>

          {isClassification ? (
            <>
              <button
                type="button"
                onClick={() => onModeChange('add_class0')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  interactionMode === 'add_class0'
                    ? 'bg-white text-[#B45309] shadow-sm'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                <span>新增 {dataset.classLabels?.[0] ?? '類別 0'}</span>
              </button>
              <button
                type="button"
                onClick={() => onModeChange('add_class1')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  interactionMode === 'add_class1'
                    ? 'bg-white text-[#0369A1] shadow-sm'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                <span>新增 {dataset.classLabels?.[1] ?? '類別 1'}</span>
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={() => onModeChange('add_class1')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                interactionMode === 'add_class1'
                  ? 'bg-white text-[#0369A1] shadow-sm'
                  : 'text-[#475569] hover:text-[#0F172A]'
              }`}
            >
              <Plus className="w-3.5 h-3.5" aria-hidden="true" />
              <span>新增觀察樣本點</span>
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          {!isClassification && (
            <button
              type="button"
              onClick={onToggleResiduals}
              className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                showResiduals
                  ? 'bg-[#FEF2F2] border-[#FECACA] text-[#B91C1C]'
                  : 'bg-white border-[#E2E8F0] text-[#475569] hover:text-[#0F172A]'
              }`}
            >
              {showResiduals ? '隱藏測試集殘差線' : '顯示測試集殘差線'}
            </button>
          )}
          {customCount > 0 && (
            <button
              type="button"
              onClick={onResetCustomPoints}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#475569] hover:text-[#0F172A] bg-white border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>清除自訂點 ({customCount})</span>
            </button>
          )}
        </div>
      </div>

      {/* Interactive Canvas */}
      <div className="relative w-full">
        <canvas
          ref={canvasRef}
          onClick={handleCanvasClick}
          onMouseMove={handleCanvasMove}
          onMouseLeave={() => {
            setHoveredEval(null);
            setHoverPixel(null);
          }}
          className="w-full h-auto block rounded-lg cursor-crosshair"
          style={{ aspectRatio: `${width} / ${height}` }}
        />

        {/* Axis labels */}
        <div className="flex items-center justify-between mt-2 text-xs text-[#64748B]">
          <span>縱軸：{yAxisTitle}</span>
          <span>橫軸：{xAxisTitle}</span>
        </div>

        {/* Hover Tooltip */}
        {hoveredEval && hoverPixel && (
          <div
            className="pointer-events-none absolute z-20 bg-[#0F172A] text-white text-xs rounded-lg px-3 py-2 shadow-lg max-w-[230px]"
            style={{
              left: Math.min(hoverPixel.x + 12, 420),
              top: Math.max(8, hoverPixel.y - 64),
            }}
          >
            <div className="font-medium mb-1">
              {hoveredEval.split === 'train' ? '訓練集樣本' : '測試集樣本'} ·{' '}
              {hoveredEval.point.id}
            </div>
            <div className="font-mono tabular-nums text-[11px] text-slate-200 space-y-0.5">
              <div>
                {result.xFeature}: {(hoveredEval.point.features[result.xFeature] ?? 0).toFixed(2)}
              </div>
              {isClassification ? (
                <>
                  <div>
                    {result.yFeature}: {(hoveredEval.point.features[result.yFeature] ?? 0).toFixed(2)}
                  </div>
                  <div>
                    真實類別：{hoveredEval.point.target} / 預測機率：
                    {((hoveredEval.probability ?? 0) * 100).toFixed(1)}%
                  </div>
                </>
              ) : (
                <>
                  <div>真實目標：{hoveredEval.point.target.toFixed(2)}</div>
                  <div>模型預測：{hoveredEval.predicted.toFixed(2)}</div>
                  <div>殘差誤差：{(hoveredEval.residual ?? 0).toFixed(2)}</div>
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Explicit Shape + Color Legend (No hue-only signaling) */}
      <div className="mt-4 pt-3 border-t border-[#F1F5F9] flex flex-wrap items-center justify-between gap-3 text-xs text-[#475569]">
        {isClassification ? (
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#D97706] inline-block" aria-hidden="true" />
              <span>實心圓點：{dataset.classLabels?.[0] ?? '類別 0'}（訓練集）</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rotate-45 bg-[#0284C7] inline-block" aria-hidden="true" />
              <span>實心菱形：{dataset.classLabels?.[1] ?? '類別 1'}（訓練集）</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border-2 border-[#0F172A] bg-white inline-block" aria-hidden="true" />
              <span>空心外框：測試集樣本</span>
            </span>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#334155] inline-block" aria-hidden="true" />
              <span>實心點：訓練樣本</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border-2 border-[#D97706] bg-white inline-block" aria-hidden="true" />
              <span>空心環：測試樣本</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-4 h-0.5 bg-[#0284C7] inline-block" aria-hidden="true" />
              <span>藍色曲線：模型擬合函數</span>
            </span>
          </div>
        )}
        <span className="text-[#64748B]">點擊畫布可即時測試或新增數據點</span>
      </div>
    </div>
  );
};
