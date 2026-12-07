import React, { useMemo, useState } from 'react';
import { BrainCircuit } from 'lucide-react';
import type { Dataset, PointEvaluation, TrainingResult } from '../ml/types';
import { getModelMetadata } from '../ml/modelsCatalog';
import {
  ComplexityTradeoffChart,
  ConfusionMatrixCard,
  FeatureImportanceCard,
  LossConvergenceChart,
  RegressionParityAndResiduals,
  RocCurveChart,
} from './DiagnosticCharts';

interface EvaluationSuiteProps {
  dataset: Dataset;
  result: TrainingResult;
  onInspectPointWithAi: (ev: PointEvaluation) => void;
}

export const EvaluationSuite: React.FC<EvaluationSuiteProps> = ({
  dataset,
  result,
  onInspectPointWithAi,
}) => {
  const [filterMode, setFilterMode] = useState<'all' | 'errors'>('all');
  const isClassification = dataset.task === 'classification';
  const modelMeta = getModelMetadata(result.modelId);

  const testRows = useMemo(() => {
    const onlyTest = result.pointEvaluations.filter((e) => e.split === 'test');
    if (isClassification) {
      return filterMode === 'errors'
        ? onlyTest.filter((e) => e.correct === false)
        : onlyTest;
    }
    const sorted = [...onlyTest].sort(
      (a, b) => Math.abs(b.residual ?? 0) - Math.abs(a.residual ?? 0)
    );
    return filterMode === 'errors' ? sorted.slice(0, 12) : sorted;
  }, [filterMode, isClassification, result.pointEvaluations]);

  return (
    <div className="max-w-[1280px] mx-auto px-6 py-8 space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-[#E2E8F0]">
        <div className="space-y-1">
          <div className="text-xs text-[#64748B]">
            {dataset.name} · {modelMeta.name} ({modelMeta.englishName}) ·{' '}
            {result.standardized ? '已開啟 Z-Score 標準化' : '原始尺度未標準化'}
          </div>
          <h1 className="text-2xl font-bold text-[#0F172A] tracking-tight">
            模型效能評估與誤差診斷
          </h1>
          <p className="text-sm text-[#475569]">
            深入檢視測試集泛化指標、特徵貢獻比重，並抽樣檢查誤判或高誤差樣本的推論邏輯。
          </p>
        </div>
      </div>

      {/* Top Evaluation Metric Strip */}
      {isClassification ? (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">測試集準確率</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0284C7]">
              {((result.testAccuracy ?? 0) * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">精確率 (Precision)</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0F172A]">
              {((result.precision ?? 0) * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">召回率 (Recall)</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0F172A]">
              {((result.recall ?? 0) * 100).toFixed(1)}%
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">F1 調和分數</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0F172A]">
              {(result.f1Score ?? 0).toFixed(3)}
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">ROC-AUC 面積</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#059669]">
              {(result.rocAuc ?? 0).toFixed(3)}
            </div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">測試集 R²</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0284C7]">
              {(result.testR2 ?? 0).toFixed(3)}
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">訓練集 R²</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0F172A]">
              {(result.trainR2 ?? 0).toFixed(3)}
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">均方根誤差 (RMSE)</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0F172A]">
              {(result.rmse ?? 0).toFixed(3)}
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">平均絕對誤差 (MAE)</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#0F172A]">
              {(result.mae ?? 0).toFixed(3)}
            </div>
          </div>
          <div className="bg-white border border-[#E2E8F0] rounded-xl p-4">
            <div className="text-xs text-[#64748B]">均方誤差 (MSE)</div>
            <div className="mt-1 text-xl font-bold font-mono tabular-nums text-[#475569]">
              {(result.mse ?? 0).toFixed(2)}
            </div>
          </div>
        </div>
      )}

      {/* Primary Visual Diagnostic Grid */}
      {isClassification && result.confusionMatrix && result.rocCurve ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <ConfusionMatrixCard
            cm={result.confusionMatrix}
            classLabels={dataset.classLabels}
          />
          <RocCurveChart rocCurve={result.rocCurve} auc={result.rocAuc ?? 0} />
        </div>
      ) : (
        <RegressionParityAndResiduals evaluations={result.pointEvaluations} />
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <FeatureImportanceCard items={result.featureImportance} />
        <ComplexityTradeoffChart data={result.complexityCurve} task={dataset.task} />
      </div>

      {result.lossHistory.length > 1 && <LossConvergenceChart data={result.lossHistory} />}

      {/* Test Set Error Inspection Table */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-[#0F172A]">測試集樣本推論明細表</h3>
            <p className="text-xs text-[#64748B]">
              點擊任一筆樣本的「AI 解析邏輯」，可將該筆特徵帶入 AI 導師逐項拆解推論原因
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#F1F5F9] rounded-lg">
            <button
              type="button"
              onClick={() => setFilterMode('all')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filterMode === 'all'
                  ? 'bg-white text-[#0F172A] shadow-sm'
                  : 'text-[#475569] hover:text-[#0F172A]'
              }`}
            >
              全部測試樣本 ({result.testCount})
            </button>
            <button
              type="button"
              onClick={() => setFilterMode('errors')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filterMode === 'errors'
                  ? 'bg-white text-[#B91C1C] shadow-sm'
                  : 'text-[#475569] hover:text-[#0F172A]'
              }`}
            >
              {isClassification ? '僅看誤判樣本' : '誤差最高前 12 筆'}
            </button>
          </div>
        </div>

        {testRows.length === 0 ? (
          <div className="py-8 text-center text-sm text-[#64748B]">
            目前測試集在此條件下沒有誤判樣本，模型預測表現完全一致。
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[#64748B]">
                  <th className="py-2.5 pr-4 font-medium">樣本編號</th>
                  {dataset.featureNames.map((fn) => (
                    <th key={fn} className="py-2.5 px-3 font-medium text-right">
                      {fn}
                    </th>
                  ))}
                  <th className="py-2.5 px-3 font-medium text-right">真實值</th>
                  <th className="py-2.5 px-3 font-medium text-right">模型預測</th>
                  <th className="py-2.5 px-3 font-medium text-right">
                    {isClassification ? '判定狀態' : '殘差 (y - ŷ)'}
                  </th>
                  <th className="py-2.5 pl-3 font-medium text-right">邏輯剖析</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F1F5F9]">
                {testRows.slice(0, 25).map((ev) => (
                  <tr key={ev.point.id} className="hover:bg-[#F8FAFC]">
                    <td className="py-2.5 pr-4 font-mono text-[#475569]">{ev.point.id}</td>
                    {dataset.featureNames.map((fn) => (
                      <td
                        key={fn}
                        className="py-2.5 px-3 font-mono tabular-nums text-right text-[#0F172A]"
                      >
                        {(ev.point.features[fn] ?? 0).toFixed(2)}
                      </td>
                    ))}
                    <td className="py-2.5 px-3 font-mono tabular-nums text-right font-medium text-[#0F172A]">
                      {isClassification ? ev.point.target : ev.point.target.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-3 font-mono tabular-nums text-right text-[#0284C7]">
                      {isClassification
                        ? `${ev.predicted} (${((ev.probability ?? 0) * 100).toFixed(0)}%)`
                        : ev.predicted.toFixed(2)}
                    </td>
                    <td className="py-2.5 px-3 text-right">
                      {isClassification ? (
                        <span
                          className={`font-medium ${
                            ev.correct ? 'text-[#047857]' : 'text-[#DC2626]'
                          }`}
                        >
                          {ev.correct ? '正確' : '誤判'}
                        </span>
                      ) : (
                        <span className="font-mono tabular-nums text-[#B45309]">
                          {(ev.residual ?? 0) >= 0 ? '+' : ''}
                          {(ev.residual ?? 0).toFixed(2)}
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pl-3 text-right">
                      <button
                        type="button"
                        onClick={() => onInspectPointWithAi(ev)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium text-[#0284C7] hover:bg-[#0284C7]/10 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <BrainCircuit className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>AI 解析邏輯</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
