import React from 'react';
import type {
  ComplexityCurvePoint,
  ConfusionMatrix,
  FeatureImportanceItem,
  LossHistoryPoint,
  PointEvaluation,
  ROCPoint,
} from '../ml/types';

export const ComplexityTradeoffChart: React.FC<{
  data: ComplexityCurvePoint[];
  task: 'classification' | 'regression';
  activeLabel?: string;
}> = ({ data, task, activeLabel }) => {
  if (data.length === 0) return null;

  const w = 520;
  const h = 210;
  const pad = { top: 18, right: 20, bottom: 34, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const allVals = data.flatMap((d) => [d.trainScore, d.testScore]);
  const rawMin = Math.min(...allVals);
  const yMin = task === 'classification' ? Math.max(0.4, Math.floor(rawMin * 10) / 10) : Math.max(-0.5, Math.floor(rawMin * 5) / 5);
  const yMax = 1.02;

  const toX = (i: number) => pad.left + (i / Math.max(1, data.length - 1)) * pw;
  const toY = (v: number) => pad.top + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  const trainPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(d.trainScore).toFixed(1)}`)
    .join(' ');
  const testPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(d.testScore).toFixed(1)}`)
    .join(' ');

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-[#0F172A]">偏差-變異權衡曲線 (Complexity Curve)</h3>
          <p className="text-xs text-[#64748B]">觀察關鍵超參數掃描下的訓練與測試分數差距</p>
        </div>
        <div className="flex items-center gap-4 text-xs text-[#475569]">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#0284C7]" aria-hidden="true" />
            <span>訓練集 {task === 'classification' ? '準確率' : 'R²'}</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#D97706]" aria-hidden="true" />
            <span>測試集 {task === 'classification' ? '準確率' : 'R²'}</span>
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = yMin + frac * (yMax - yMin);
          const gy = pad.top + (1 - frac) * ph;
          return (
            <g key={frac}>
              <line x1={pad.left} y1={gy} x2={pad.left + pw} y2={gy} stroke="#F1F5F9" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={gy + 4}
                textAnchor="end"
                className="fill-[#64748B] text-[10px] font-mono tabular-nums"
              >
                {task === 'classification' ? `${Math.round(val * 100)}%` : val.toFixed(2)}
              </text>
            </g>
          );
        })}

        <path d={trainPath} fill="none" stroke="#0284C7" strokeWidth="2.2" />
        <path d={testPath} fill="none" stroke="#D97706" strokeWidth="2.2" />

        {data.map((d, i) => {
          const cx = toX(i);
          const isHighlight = activeLabel && d.paramLabel === activeLabel;
          return (
            <g key={d.paramLabel}>
              {isHighlight && (
                <line
                  x1={cx}
                  y1={pad.top}
                  x2={cx}
                  y2={pad.top + ph}
                  stroke="#0F172A"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
              )}
              <circle cx={cx} cy={toY(d.trainScore)} r={isHighlight ? 4.5 : 3} fill="#0284C7" />
              <circle cx={cx} cy={toY(d.testScore)} r={isHighlight ? 4.5 : 3} fill="#D97706" />
              <text
                x={cx}
                y={pad.top + ph + 16}
                textAnchor="middle"
                className="fill-[#64748B] text-[10px] font-mono"
              >
                {d.paramLabel}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

export const LossConvergenceChart: React.FC<{ data: LossHistoryPoint[] }> = ({ data }) => {
  if (data.length < 2) return null;
  const w = 520;
  const h = 190;
  const pad = { top: 16, right: 20, bottom: 32, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const allVals = data.flatMap((d) => [d.trainLoss, d.testLoss]);
  const yMax = Math.max(0.2, Math.max(...allVals) * 1.08);

  const toX = (i: number) => pad.left + (i / Math.max(1, data.length - 1)) * pw;
  const toY = (v: number) => pad.top + (1 - v / Math.max(1e-6, yMax)) * ph;

  const trainPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(d.trainLoss).toFixed(1)}`)
    .join(' ');
  const testPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(d.testLoss).toFixed(1)}`)
    .join(' ');

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-[#0F172A]">優化收斂損失曲線 (Loss History)</h3>
          <p className="text-xs text-[#64748B]">隨迭代步數觀察訓練誤差與測試誤差下降軌跡</p>
        </div>
        <div className="flex items-center gap-4 text-xs text-[#475569]">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#0284C7]" aria-hidden="true" />
            <span>訓練損失</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#DC2626]" aria-hidden="true" />
            <span>測試損失</span>
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
        {[0, 0.5, 1].map((f) => {
          const gy = pad.top + (1 - f) * ph;
          return (
            <g key={f}>
              <line x1={pad.left} y1={gy} x2={pad.left + pw} y2={gy} stroke="#F1F5F9" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={gy + 4}
                textAnchor="end"
                className="fill-[#64748B] text-[10px] font-mono tabular-nums"
              >
                {(f * yMax).toFixed(2)}
              </text>
            </g>
          );
        })}
        <path d={trainPath} fill="none" stroke="#0284C7" strokeWidth="2.2" />
        <path d={testPath} fill="none" stroke="#DC2626" strokeWidth="2.0" strokeDasharray="4 2" />
        <text x={pad.left} y={pad.top + ph + 16} className="fill-[#64748B] text-[10px] font-mono">
          Step {data[0].step}
        </text>
        <text
          x={pad.left + pw}
          y={pad.top + ph + 16}
          textAnchor="end"
          className="fill-[#64748B] text-[10px] font-mono"
        >
          Step {data[data.length - 1].step}
        </text>
      </svg>
    </div>
  );
};

export const ConfusionMatrixCard: React.FC<{
  cm: ConfusionMatrix;
  classLabels?: [string, string];
}> = ({ cm, classLabels }) => {
  const total = Math.max(1, cm.tp + cm.fp + cm.fn + cm.tn);
  const c0 = classLabels?.[0] ?? '類別 0';
  const c1 = classLabels?.[1] ?? '類別 1';

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
      <h3 className="text-sm font-semibold text-[#0F172A]">測試集混淆矩陣 (Confusion Matrix)</h3>
      <p className="text-xs text-[#64748B] mb-4">直觀檢視誤報 (FP) 與漏報 (FN) 的分佈情況</p>

      <div className="grid grid-cols-[90px_1fr_1fr] gap-2 text-xs">
        <div />
        <div className="text-center font-medium text-[#475569] py-1">預測：{c0}</div>
        <div className="text-center font-medium text-[#475569] py-1">預測：{c1}</div>

        <div className="flex items-center justify-end pr-2 font-medium text-[#475569]">實際：{c0}</div>
        <div className="bg-[#ECFDF5] border border-[#A7F3D0] rounded-lg p-3 text-center">
          <div className="text-lg font-bold font-mono tabular-nums text-[#065F46]">{cm.tn}</div>
          <div className="text-[11px] text-[#047857]">真陰性 TN ({((cm.tn / total) * 100).toFixed(0)}%)</div>
        </div>
        <div className="bg-[#FEF2F2] border border-[#FECACA] rounded-lg p-3 text-center">
          <div className="text-lg font-bold font-mono tabular-nums text-[#991B1B]">{cm.fp}</div>
          <div className="text-[11px] text-[#B91C1C]">假陽性 FP ({((cm.fp / total) * 100).toFixed(0)}%)</div>
        </div>

        <div className="flex items-center justify-end pr-2 font-medium text-[#475569]">實際：{c1}</div>
        <div className="bg-[#FFFBEB] border border-[#FDE68A] rounded-lg p-3 text-center">
          <div className="text-lg font-bold font-mono tabular-nums text-[#92400E]">{cm.fn}</div>
          <div className="text-[11px] text-[#B45309]">假陰性 FN ({((cm.fn / total) * 100).toFixed(0)}%)</div>
        </div>
        <div className="bg-[#EFF6FF] border border-[#BFDBFE] rounded-lg p-3 text-center">
          <div className="text-lg font-bold font-mono tabular-nums text-[#1E40AF]">{cm.tp}</div>
          <div className="text-[11px] text-[#1D4ED8]">真陽性 TP ({((cm.tp / total) * 100).toFixed(0)}%)</div>
        </div>
      </div>
    </div>
  );
};

export const RocCurveChart: React.FC<{ rocCurve: ROCPoint[]; auc: number }> = ({
  rocCurve,
  auc,
}) => {
  const w = 360;
  const h = 240;
  const pad = { top: 16, right: 20, bottom: 36, left: 44 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const sorted = [...rocCurve].sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
  const pathD = sorted
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${(pad.left + pt.fpr * pw).toFixed(1)} ${(
          pad.top +
          (1 - pt.tpr) * ph
        ).toFixed(1)}`
    )
    .join(' ');
  const areaD = `${pathD} L ${pad.left + pw} ${pad.top + ph} L ${pad.left} ${pad.top + ph} Z`;

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="text-sm font-semibold text-[#0F172A]">ROC 曲線與曲線下面積</h3>
          <p className="text-xs text-[#64748B]">衡量不同分類閾值下的辨識靈敏度</p>
        </div>
        <div className="text-sm font-mono font-semibold tabular-nums text-[#0284C7]">
          AUC = {auc.toFixed(3)}
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
        <rect x={pad.left} y={pad.top} width={pw} height={ph} fill="#F8FAFC" stroke="#E2E8F0" />
        <line
          x1={pad.left}
          y1={pad.top + ph}
          x2={pad.left + pw}
          y2={pad.top}
          stroke="#94A3B8"
          strokeDasharray="4 3"
          strokeWidth="1.2"
        />
        <path d={areaD} fill="rgba(2, 132, 199, 0.14)" />
        <path d={pathD} fill="none" stroke="#0284C7" strokeWidth="2.4" />
        <text
          x={pad.left + pw / 2}
          y={pad.top + ph + 24}
          textAnchor="middle"
          className="fill-[#64748B] text-[10px]"
        >
          假陽性率 (False Positive Rate)
        </text>
        <text
          x={14}
          y={pad.top + ph / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + ph / 2})`}
          className="fill-[#64748B] text-[10px]"
        >
          真陽性率 (TPR)
        </text>
      </svg>
    </div>
  );
};

export const RegressionParityAndResiduals: React.FC<{
  evaluations: PointEvaluation[];
}> = ({ evaluations }) => {
  const testEvals = evaluations.filter((e) => e.split === 'test');
  if (testEvals.length === 0) return null;

  const w = 380;
  const h = 230;
  const pad = { top: 16, right: 20, bottom: 34, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const allVals = testEvals.flatMap((e) => [e.point.target, e.predicted]);
  const vMin = Math.min(...allVals);
  const vMax = Math.max(...allVals);
  const span = Math.max(1e-4, vMax - vMin);

  const toX = (v: number) => pad.left + ((v - vMin) / span) * pw;
  const toY = (v: number) => pad.top + (1 - (v - vMin) / span) * ph;

  const residuals = testEvals.map((e) => e.residual ?? 0);
  const maxAbsRes = Math.max(1e-4, ...residuals.map((r) => Math.abs(r)));

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
      {/* Parity Plot */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-[#0F172A]">真實值 vs. 預測值對照圖</h3>
        <p className="text-xs text-[#64748B] mb-3">樣本越貼近對角線 y = ŷ，代表預測越準確</p>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
          <rect x={pad.left} y={pad.top} width={pw} height={ph} fill="#F8FAFC" stroke="#E2E8F0" />
          <line
            x1={pad.left}
            y1={pad.top + ph}
            x2={pad.left + pw}
            y2={pad.top}
            stroke="#0F172A"
            strokeDasharray="4 3"
            strokeWidth="1.2"
          />
          {testEvals.map((ev) => (
            <circle
              key={ev.point.id}
              cx={toX(ev.point.target)}
              cy={toY(ev.predicted)}
              r="3.8"
              fill="#0284C7"
              fillOpacity="0.8"
            />
          ))}
          <text
            x={pad.left + pw / 2}
            y={pad.top + ph + 24}
            textAnchor="middle"
            className="fill-[#64748B] text-[10px]"
          >
            真實目標值 y
          </text>
        </svg>
      </div>

      {/* Residual Plot */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-[#0F172A]">測試集殘差散佈圖 (Residuals)</h3>
        <p className="text-xs text-[#64748B] mb-3">檢驗誤差是否隨機分佈於零線上下、無系統性偏誤</p>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
          <rect x={pad.left} y={pad.top} width={pw} height={ph} fill="#F8FAFC" stroke="#E2E8F0" />
          <line
            x1={pad.left}
            y1={pad.top + ph / 2}
            x2={pad.left + pw}
            y2={pad.top + ph / 2}
            stroke="#0F172A"
            strokeDasharray="4 3"
            strokeWidth="1.2"
          />
          {testEvals.map((ev) => {
            const res = ev.residual ?? 0;
            const cy = pad.top + ph / 2 - (res / maxAbsRes) * (ph * 0.44);
            return (
              <circle
                key={ev.point.id}
                cx={toX(ev.predicted)}
                cy={cy}
                r="3.8"
                fill={Math.abs(res) > maxAbsRes * 0.65 ? '#DC2626' : '#D97706'}
                fillOpacity="0.8"
              />
            );
          })}
          <text
            x={pad.left + pw / 2}
            y={pad.top + ph + 24}
            textAnchor="middle"
            className="fill-[#64748B] text-[10px]"
          >
            模型預測值 ŷ
          </text>
        </svg>
      </div>
    </div>
  );
};

export const FeatureImportanceCard: React.FC<{ items: FeatureImportanceItem[] }> = ({ items }) => {
  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
      <h3 className="text-sm font-semibold text-[#0F172A]">特徵相對重要度 (Feature Importance)</h3>
      <p className="text-xs text-[#64748B] mb-4">依據模型權重或樹不純度下降量估算各特徵貢獻比重</p>
      <div className="space-y-3">
        {items.map((item) => (
          <div key={item.feature} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[#0F172A] truncate max-w-[70%]">{item.label}</span>
              <span className="font-mono tabular-nums text-[#475569]">
                {(item.importance * 100).toFixed(1)}%
              </span>
            </div>
            <div className="h-2 bg-[#F1F5F9] rounded-full overflow-hidden">
              <div
                className="h-full bg-[#0284C7] rounded-full transition-all duration-200"
                style={{ width: `${Math.max(3, item.importance * 100)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
