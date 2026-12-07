import React from 'react';
import {
  BrainCircuit,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  StepForward,
} from 'lucide-react';
import { MODELS_CATALOG, getModelMetadata } from '../ml/modelsCatalog';
import { PRESET_DATASET_IDS, buildPresetDataset } from '../ml/datasets';
import type {
  Dataset,
  HyperparameterValues,
  ModelId,
  TrainingResult,
} from '../ml/types';
import {
  CanvasInteractionMode,
  VisualizationCanvas,
} from './VisualizationCanvas';
import {
  ComplexityTradeoffChart,
  LossConvergenceChart,
} from './DiagnosticCharts';

interface LabWorkbenchProps {
  dataset: Dataset;
  modelId: ModelId;
  params: HyperparameterValues;
  trainRatio: number;
  noiseLevel: number;
  standardized: boolean;
  xFeature: string;
  yFeature: string;
  result: TrainingResult;
  probeFeatures: Record<string, number>;
  interactionMode: CanvasInteractionMode;
  showResiduals: boolean;
  isPlaying: boolean;
  onDatasetChange: (datasetId: string) => void;
  onModelChange: (modelId: ModelId) => void;
  onParamChange: (key: string, value: number) => void;
  onResetParams: () => void;
  onTrainRatioChange: (ratio: number) => void;
  onNoiseChange: (noise: number) => void;
  onStandardizedChange: (val: boolean) => void;
  onAxisChange: (axis: 'x' | 'y', feature: string) => void;
  onModeChange: (mode: CanvasInteractionMode) => void;
  onProbeSelect: (xVal: number, yVal: number) => void;
  onAddPoint: (xVal: number, yVal: number, target: number) => void;
  onResetCustomPoints: () => void;
  onToggleResiduals: () => void;
  onTogglePlay: () => void;
  onStepForward: () => void;
  onRequestAiExplain: () => void;
}

export const LabWorkbench: React.FC<LabWorkbenchProps> = ({
  dataset,
  modelId,
  params,
  trainRatio,
  noiseLevel,
  standardized,
  xFeature,
  yFeature,
  result,
  probeFeatures,
  interactionMode,
  showResiduals,
  isPlaying,
  onDatasetChange,
  onModelChange,
  onParamChange,
  onResetParams,
  onTrainRatioChange,
  onNoiseChange,
  onStandardizedChange,
  onAxisChange,
  onModeChange,
  onProbeSelect,
  onAddPoint,
  onResetCustomPoints,
  onToggleResiduals,
  onTogglePlay,
  onStepForward,
  onRequestAiExplain,
}) => {
  const isClassification = dataset.task === 'classification';
  const availableModels = MODELS_CATALOG.filter((m) =>
    m.supportedTasks.includes(dataset.task)
  );
  const activeModelMeta = getModelMetadata(modelId);
  const probeExplain = result.predictPoint(probeFeatures);

  // Overfitting / Underfitting status label (text + icon/color paired)
  const fitDiagnosis = (() => {
    if (isClassification) {
      const tr = result.trainAccuracy ?? 0;
      const te = result.testAccuracy ?? 0;
      const gap = tr - te;
      if (te < 0.68 && tr < 0.72) {
        return { label: '欠擬合 (高偏差)', tone: 'text-[#B45309] bg-[#FFFBEB] border-[#FDE68A]' };
      }
      if (gap > 0.12) {
        return { label: '過擬合傾向 (高變異)', tone: 'text-[#B91C1C] bg-[#FEF2F2] border-[#FECACA]' };
      }
      return { label: '良好泛化狀態', tone: 'text-[#047857] bg-[#ECFDF5] border-[#A7F3D0]' };
    }
    const tr = result.trainR2 ?? 0;
    const te = result.testR2 ?? 0;
    const gap = tr - te;
    if (te < 0.45 && tr < 0.55) {
      return { label: '欠擬合 (高偏差)', tone: 'text-[#B45309] bg-[#FFFBEB] border-[#FDE68A]' };
    }
    if (gap > 0.16) {
      return { label: '過擬合傾向 (高變異)', tone: 'text-[#B91C1C] bg-[#FEF2F2] border-[#FECACA]' };
    }
    return { label: '良好擬合狀態', tone: 'text-[#047857] bg-[#ECFDF5] border-[#A7F3D0]' };
  })();

  const presetMetaList = PRESET_DATASET_IDS.map((id) => {
    const d = buildPresetDataset(id);
    return { id: d.id, name: d.name, task: d.task };
  });

  const activeComplexityLabel = (() => {
    if (modelId === 'knn') return `K=${Math.round(params.k ?? 5)}`;
    if (modelId === 'decision_tree') return `深度 ${Math.round(params.maxDepth ?? 4)}`;
    if (modelId === 'random_forest') return `${Math.round(params.nEstimators ?? 15)}棵樹`;
    if (modelId === 'poly_ridge') return `${Math.round(params.degree ?? 3)}階`;
    return undefined;
  })();

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      {/* Top Dataset & Task Header Strip */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-[#E2E8F0]">
        <div className="space-y-1 max-w-2xl">
          <div className="flex items-center gap-2 text-xs text-[#64748B]">
            <span>{dataset.task === 'classification' ? '監督式分類任務' : '監督式迴歸任務'}</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-nums">總樣本 {dataset.points.length} 筆</span>
            <span aria-hidden="true">·</span>
            <span className="tabular-nums">
              訓練 {result.trainCount} / 測試 {result.testCount}
            </span>
          </div>
          <h1 className="text-2xl font-bold text-[#0F172A] tracking-tight text-balance">
            {dataset.name}
          </h1>
          <p className="text-sm text-[#475569] leading-relaxed">{dataset.description}</p>
        </div>

        {/* Dataset Quick Switcher */}
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <label htmlFor="dataset-select" className="text-xs font-medium text-[#475569]">
            實驗數據集：
          </label>
          <select
            id="dataset-select"
            value={dataset.isSynthetic ? dataset.id : '__custom__'}
            onChange={(e) => {
              if (e.target.value !== '__custom__') onDatasetChange(e.target.value);
            }}
            className="px-3 py-2 text-sm bg-white border border-[#CBD5E1] rounded-lg text-[#0F172A] focus:outline-2 focus:outline-[#0284C7]"
          >
            {presetMetaList.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}（{d.task === 'classification' ? '分類' : '迴歸'}）
              </option>
            ))}
            {!dataset.isSynthetic && (
              <option value="__custom__">{dataset.name}（自訂匯入）</option>
            )}
          </select>
        </div>
      </div>

      {/* 4-Column Real-Time Performance Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {isClassification ? (
          <>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5">
              <div className="text-xs text-[#64748B]">訓練集準確率 (Train Acc)</div>
              <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#0F172A]">
                {((result.trainAccuracy ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5">
              <div className="text-xs text-[#64748B]">測試集準確率 (Test Acc)</div>
              <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#0284C7]">
                {((result.testAccuracy ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5">
              <div className="text-xs text-[#64748B]">F1 分數 / ROC-AUC</div>
              <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#0F172A]">
                {(result.f1Score ?? 0).toFixed(2)}{' '}
                <span className="text-sm font-normal text-[#64748B]">
                  / {(result.rocAuc ?? 0).toFixed(2)}
                </span>
              </div>
            </div>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5 flex flex-col justify-between">
              <div className="text-xs text-[#64748B]">擬合診斷狀態</div>
              <div className="mt-1">
                <span
                  className={`inline-block text-xs font-medium px-2.5 py-1 rounded-md border ${fitDiagnosis.tone}`}
                >
                  {fitDiagnosis.label}
                </span>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5">
              <div className="text-xs text-[#64748B]">訓練集解釋力 (Train R²)</div>
              <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#0F172A]">
                {(result.trainR2 ?? 0).toFixed(3)}
              </div>
            </div>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5">
              <div className="text-xs text-[#64748B]">測試集解釋力 (Test R²)</div>
              <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#0284C7]">
                {(result.testR2 ?? 0).toFixed(3)}
              </div>
            </div>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5">
              <div className="text-xs text-[#64748B]">均方根誤差 (RMSE / MAE)</div>
              <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-[#0F172A]">
                {(result.rmse ?? 0).toFixed(2)}{' '}
                <span className="text-sm font-normal text-[#64748B]">
                  / {(result.mae ?? 0).toFixed(2)}
                </span>
              </div>
            </div>
            <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3.5 flex flex-col justify-between">
              <div className="text-xs text-[#64748B]">擬合診斷狀態</div>
              <div className="mt-1">
                <span
                  className={`inline-block text-xs font-medium px-2.5 py-1 rounded-md border ${fitDiagnosis.tone}`}
                >
                  {fitDiagnosis.label}
                </span>
              </div>
            </div>
          </>
        )}
      </div>

      {/* Two-Zone Sandbox Layout: Left Interactive Stage (65%) + Right Control Deck (35%) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left Interactive Stage */}
        <div className="xl:col-span-8 space-y-5">
          <VisualizationCanvas
            dataset={dataset}
            result={result}
            probeFeatures={probeFeatures}
            interactionMode={interactionMode}
            onModeChange={onModeChange}
            onProbeSelect={onProbeSelect}
            onAddPoint={onAddPoint}
            onResetCustomPoints={onResetCustomPoints}
            showResiduals={showResiduals}
            onToggleResiduals={onToggleResiduals}
          />

          {/* Step-by-step Playback Controls + Model Mechanism Note */}
          <div className="bg-white border border-[#E2E8F0] rounded-xl px-5 py-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onTogglePlay}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-[#0F172A] hover:bg-[#1E293B] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {isPlaying ? (
                  <>
                    <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>暫停演進</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>自動演進參數</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={onStepForward}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#0F172A] bg-[#F1F5F9] hover:bg-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <StepForward className="w-3.5 h-3.5" aria-hidden="true" />
                <span>單步推進</span>
              </button>
              <button
                type="button"
                onClick={onResetParams}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#475569] hover:text-[#0F172A] border border-[#E2E8F0] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>重設超參數</span>
              </button>
            </div>
            <p className="text-xs text-[#475569] font-mono">{result.modelSummaryText}</p>
          </div>

          {/* Complexity Tradeoff & Loss Charts */}
          <ComplexityTradeoffChart
            data={result.complexityCurve}
            task={dataset.task}
            activeLabel={activeComplexityLabel}
          />
          {result.lossHistory.length > 1 && (
            <LossConvergenceChart data={result.lossHistory} />
          )}
        </div>

        {/* Right Control & Concept Deck */}
        <aside className="xl:col-span-4 space-y-5">
          {/* Model Selector & Hyperparameters */}
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-[#0284C7]" aria-hidden="true" />
                <h2 className="text-base font-semibold text-[#0F172A]">模型與超參數控制盤</h2>
              </div>
              <span className="text-xs font-mono text-[#64748B]">{activeModelMeta.englishName}</span>
            </div>

            {/* Model Switcher */}
            <div>
              <div className="text-xs font-medium text-[#475569] mb-2">選擇監督式演算法</div>
              <div className="grid grid-cols-2 gap-2">
                {availableModels.map((m) => {
                  const selected = m.id === modelId;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => onModelChange(m.id)}
                      className={`px-3 py-2 text-left text-xs font-medium rounded-lg border transition-colors cursor-pointer ${
                        selected
                          ? 'bg-[#0284C7]/10 border-[#0284C7] text-[#0369A1]'
                          : 'bg-white border-[#E2E8F0] text-[#475569] hover:border-[#CBD5E1] hover:text-[#0F172A]'
                      }`}
                    >
                      <div className="truncate">{m.name}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Dynamic Hyperparameter Sliders */}
            <div className="pt-3 border-t border-[#F1F5F9] space-y-4">
              {activeModelMeta.hyperparameters.map((hp) => {
                const val = params[hp.key] ?? hp.defaultValue;
                const displayVal = hp.format
                  ? hp.format(val)
                  : `${Number.isInteger(hp.step) ? val : val.toFixed(2)}${hp.unit ? ` ${hp.unit}` : ''}`;

                return (
                  <div key={hp.key} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor={`hp-${hp.key}`} className="font-medium text-[#0F172A]">
                        {hp.label}{' '}
                        <span className="font-mono text-[#64748B]">({hp.symbol})</span>
                      </label>
                      <span className="font-mono font-semibold tabular-nums text-[#0284C7]">
                        {displayVal}
                      </span>
                    </div>
                    <input
                      id={`hp-${hp.key}`}
                      type="range"
                      min={hp.min}
                      max={hp.max}
                      step={hp.step}
                      value={val}
                      onChange={(e) => onParamChange(hp.key, Number(e.target.value))}
                      className="w-full lab-slider"
                    />
                    <p className="text-[11px] text-[#64748B] leading-snug">{hp.description}</p>
                  </div>
                );
              })}
            </div>

            {/* Data Preprocessing & Split Settings */}
            <div className="pt-4 border-t border-[#F1F5F9] space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-xs font-medium text-[#0F172A]">特徵標準化 (Z-Score)</div>
                  <div className="text-[11px] text-[#64748B]">
                    {activeModelMeta.scalingSensitive
                      ? '此模型對特徵尺度敏感，建議開啟'
                      : '樹狀模型對單調尺度縮放不敏感'}
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={standardized}
                  onClick={() => onStandardizedChange(!standardized)}
                  className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors ${
                    standardized ? 'bg-[#0284C7]' : 'bg-[#CBD5E1]'
                  }`}
                >
                  <span
                    className={`pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow transition ${
                      standardized ? 'translate-x-5' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="train-ratio-slider" className="font-medium text-[#0F172A]">
                    訓練集比例 (Train Split)
                  </label>
                  <span className="font-mono font-semibold tabular-nums text-[#0F172A]">
                    {Math.round(trainRatio * 100)}%
                  </span>
                </div>
                <input
                  id="train-ratio-slider"
                  type="range"
                  min={0.5}
                  max={0.9}
                  step={0.05}
                  value={trainRatio}
                  onChange={(e) => onTrainRatioChange(Number(e.target.value))}
                  className="w-full lab-slider"
                />
              </div>

              {dataset.isSynthetic && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <label htmlFor="noise-slider" className="font-medium text-[#0F172A]">
                      數據雜訊強度 (Noise σ)
                    </label>
                    <span className="font-mono font-semibold tabular-nums text-[#0F172A]">
                      {noiseLevel.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="noise-slider"
                    type="range"
                    min={0.02}
                    max={0.45}
                    step={0.02}
                    value={noiseLevel}
                    onChange={(e) => onNoiseChange(Number(e.target.value))}
                    className="w-full lab-slider"
                  />
                </div>
              )}

              {/* Axis Selector when dataset has > 2 features */}
              {dataset.featureNames.length > 2 && (
                <div className="grid grid-cols-2 gap-2 pt-1">
                  <div>
                    <label htmlFor="x-feat" className="block text-[11px] text-[#64748B] mb-1">
                      投影 X 軸特徵
                    </label>
                    <select
                      id="x-feat"
                      value={xFeature}
                      onChange={(e) => onAxisChange('x', e.target.value)}
                      className="w-full px-2.5 py-1.5 text-xs bg-white border border-[#CBD5E1] rounded-md"
                    >
                      {dataset.featureNames.map((fn) => (
                        <option key={fn} value={fn}>
                          {dataset.featureLabels[fn] ?? fn}
                        </option>
                      ))}
                    </select>
                  </div>
                  {isClassification && (
                    <div>
                      <label htmlFor="y-feat" className="block text-[11px] text-[#64748B] mb-1">
                        投影 Y 軸特徵
                      </label>
                      <select
                        id="y-feat"
                        value={yFeature}
                        onChange={(e) => onAxisChange('y', e.target.value)}
                        className="w-full px-2.5 py-1.5 text-xs bg-white border border-[#CBD5E1] rounded-md"
                      >
                        {dataset.featureNames.map((fn) => (
                          <option key={fn} value={fn}>
                            {dataset.featureLabels[fn] ?? fn}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Live Probe Prediction Inspector */}
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#0F172A]">單點預測探針拆解</h3>
              <span className="text-xs font-mono tabular-nums text-[#64748B]">
                ({(probeFeatures[xFeature] ?? 0).toFixed(2)}
                {isClassification ? `, ${(probeFeatures[yFeature] ?? 0).toFixed(2)}` : ''})
              </span>
            </div>

            <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg px-3.5 py-3 flex items-center justify-between">
              <div>
                <div className="text-[11px] text-[#64748B]">模型即時推論輸出</div>
                <div className="text-base font-bold text-[#0F172A] mt-0.5">
                  {isClassification
                    ? probeExplain.predictedLabel
                    : `${probeExplain.predictedValue.toFixed(2)}`}
                </div>
              </div>
              {probeExplain.probability !== undefined && (
                <div className="text-right">
                  <div className="text-[11px] text-[#64748B]">正類機率</div>
                  <div className="text-base font-bold font-mono tabular-nums text-[#0284C7]">
                    {(probeExplain.probability * 100).toFixed(1)}%
                  </div>
                </div>
              )}
            </div>

            <div className="space-y-1.5">
              <div className="text-xs font-medium text-[#475569]">推論步驟邏輯：</div>
              <ul className="space-y-1.5 text-xs text-[#334155]">
                {probeExplain.reasoningSteps.map((step, idx) => (
                  <li key={idx} className="leading-relaxed">
                    {idx + 1}. {step}
                  </li>
                ))}
              </ul>
            </div>

            <button
              type="button"
              onClick={onRequestAiExplain}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] rounded-lg transition-colors cursor-pointer"
            >
              <BrainCircuit className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>請 AI 深入解析此預測背後邏輯</span>
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
};
