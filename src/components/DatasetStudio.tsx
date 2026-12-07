import React, { useMemo, useRef, useState } from 'react';
import { BrainCircuit, Download, Plus, Trash2, Upload } from 'lucide-react';
import { computeDatasetStats, parseCsvToDataset } from '../ml/datasets';
import type { DataPoint, Dataset } from '../ml/types';

interface DatasetStudioProps {
  dataset: Dataset;
  onReplaceDataset: (nextDataset: Dataset) => void;
  onDeletePoint: (pointId: string) => void;
  onAddManualPoint: (point: DataPoint) => void;
  onRequestAiDataAnalysis: () => void;
}

export const DatasetStudio: React.FC<DatasetStudioProps> = ({
  dataset,
  onReplaceDataset,
  onDeletePoint,
  onAddManualPoint,
  onRequestAiDataAnalysis,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [newRowValues, setNewRowValues] = useState<Record<string, string>>({});
  const [newTargetValue, setNewTargetValue] = useState('');

  const stats = useMemo(() => computeDatasetStats(dataset), [dataset]);

  const filteredPoints = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return dataset.points;
    return dataset.points.filter(
      (p) =>
        p.id.toLowerCase().includes(q) ||
        String(p.target).includes(q) ||
        Object.values(p.features).some((v) => String(v).includes(q))
    );
  }, [dataset.points, searchTerm]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);

    try {
      const text = await file.text();
      const parsed = parseCsvToDataset(text, file.name);
      if (parsed.error || !parsed.dataset) {
        setUploadError(parsed.error ?? '無法解析此 CSV 檔案。');
      } else {
        onReplaceDataset(parsed.dataset);
      }
    } catch {
      setUploadError('讀取檔案時發生錯誤，請確認為純文字 UTF-8 CSV 格式。');
    } finally {
      e.target.value = '';
    }
  };

  const handleDownloadCsv = () => {
    const headers = [...dataset.featureNames, 'target'].join(',');
    const rows = dataset.points.map((p) =>
      [...dataset.featureNames.map((fn) => p.features[fn] ?? 0), p.target].join(',')
    );
    const csvContent = [headers, ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${dataset.id}_dataset.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleInsertRow = (e: React.FormEvent) => {
    e.preventDefault();
    const features: Record<string, number> = {};
    for (const fn of dataset.featureNames) {
      const parsed = Number(newRowValues[fn] ?? stats.featureMeans[fn] ?? 0);
      if (!Number.isFinite(parsed)) return;
      features[fn] = parsed;
    }
    const targetNum = Number(newTargetValue || (dataset.task === 'classification' ? 1 : stats.targetMean));
    if (!Number.isFinite(targetNum)) return;

    onAddManualPoint({
      id: `manual-${Date.now().toString().slice(-5)}`,
      features,
      target: dataset.task === 'classification' ? (targetNum >= 0.5 ? 1 : 0) : targetNum,
      isCustom: true,
    });
    setNewRowValues({});
    setNewTargetValue('');
  };

  return (
    <div className="max-w-[1280px] mx-auto px-6 py-8 space-y-6">
      {/* Header & Actions */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-[#E2E8F0]">
        <div className="space-y-1 max-w-2xl">
          <div className="text-xs text-[#64748B]">
            {dataset.name} · 共 {stats.count} 筆樣本 · {dataset.featureNames.length} 個數值特徵
          </div>
          <h1 className="text-2xl font-bold text-[#0F172A] tracking-tight">
            數據集整理與統計探勘工作台
          </h1>
          <p className="text-sm text-[#475569]">
            檢視特徵分佈與相關係數、編輯或匯入自己的 CSV 數據，並呼叫 AI 分析整理後的資料結構與建議模型。
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileUpload}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#0F172A] bg-white border border-[#CBD5E1] hover:bg-[#F8FAFC] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            <span>匯入 CSV 數據</span>
          </button>
          <button
            type="button"
            onClick={handleDownloadCsv}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#0F172A] bg-white border border-[#CBD5E1] hover:bg-[#F8FAFC] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>匯出目前 CSV</span>
          </button>
          <button
            type="button"
            onClick={onRequestAiDataAnalysis}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <BrainCircuit className="w-4 h-4" aria-hidden="true" />
            <span>AI 診斷數據並推薦模型</span>
          </button>
        </div>
      </div>

      {uploadError && (
        <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs rounded-lg px-4 py-3">
          {uploadError}
        </div>
      )}

      {/* Feature Statistical Profile Table */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h2 className="text-sm font-semibold text-[#0F172A]">特徵描述統計與目標相關性</h2>
            <p className="text-xs text-[#64748B]">
              皮爾森相關係數 (r) 反映單一特徵與目標變數的線性關聯強度；若各特徵標準差落差過大，建議於實驗室開啟 Z-Score 標準化。
            </p>
          </div>
          {stats.classBalance && (
            <div className="text-xs font-mono tabular-nums text-[#475569]">
              類別分佈：{dataset.classLabels?.[0] ?? '0'} ({stats.classBalance.class0}) /{' '}
              {dataset.classLabels?.[1] ?? '1'} ({stats.classBalance.class1})
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-[#E2E8F0] text-[#64748B]">
                <th className="py-2.5 pr-4 font-medium">特徵名稱</th>
                <th className="py-2.5 px-3 font-medium text-right">平均值 (Mean)</th>
                <th className="py-2.5 px-3 font-medium text-right">標準差 (Std)</th>
                <th className="py-2.5 px-3 font-medium text-right">最小值 (Min)</th>
                <th className="py-2.5 px-3 font-medium text-right">最大值 (Max)</th>
                <th className="py-2.5 pl-4 font-medium">與目標線性相關係數 (r)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {dataset.featureNames.map((fn) => {
                const corr = stats.featureCorrelations[fn] ?? 0;
                const barWidth = Math.min(100, Math.abs(corr) * 100);
                return (
                  <tr key={fn} className="hover:bg-[#F8FAFC]">
                    <td className="py-3 pr-4 font-medium text-[#0F172A]">
                      {dataset.featureLabels[fn] ?? fn}{' '}
                      <span className="font-mono text-[#64748B]">({fn})</span>
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-right text-[#0F172A]">
                      {(stats.featureMeans[fn] ?? 0).toFixed(2)}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-right text-[#475569]">
                      {(stats.featureStds[fn] ?? 0).toFixed(2)}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-right text-[#475569]">
                      {(stats.featureMins[fn] ?? 0).toFixed(2)}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-right text-[#475569]">
                      {(stats.featureMaxs[fn] ?? 0).toFixed(2)}
                    </td>
                    <td className="py-3 pl-4 min-w-[200px]">
                      <div className="flex items-center gap-3">
                        <span
                          className={`w-14 font-mono tabular-nums text-right ${
                            corr >= 0 ? 'text-[#0284C7]' : 'text-[#D97706]'
                          }`}
                        >
                          {corr >= 0 ? '+' : ''}
                          {corr.toFixed(3)}
                        </span>
                        <div className="flex-1 h-2 bg-[#F1F5F9] rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              corr >= 0 ? 'bg-[#0284C7]' : 'bg-[#D97706]'
                            }`}
                            style={{ width: `${Math.max(4, barWidth)}%` }}
                          />
                        </div>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Add Row Form + Editable Data Table */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-[#0F172A]">整理與檢視樣本資料列</h2>
            <p className="text-xs text-[#64748B]">
              可直接新增或刪除異常列，實驗室圖表與模型訓練結果將同步更新
            </p>
          </div>
          <input
            type="search"
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            placeholder="搜尋編號或數值..."
            className="px-3 py-1.5 text-xs bg-[#F8FAFC] border border-[#CBD5E1] rounded-lg w-full sm:w-56 focus:outline-2 focus:outline-[#0284C7]"
          />
        </div>

        {/* Manual Row Insertion */}
        <form
          onSubmit={handleInsertRow}
          className="flex flex-wrap items-end gap-2.5 p-3.5 bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg"
        >
          {dataset.featureNames.map((fn) => (
            <div key={fn} className="w-28">
              <label htmlFor={`add-${fn}`} className="block text-[11px] text-[#475569] mb-1 truncate">
                {fn}
              </label>
              <input
                id={`add-${fn}`}
                type="number"
                step="any"
                placeholder={(stats.featureMeans[fn] ?? 0).toFixed(1)}
                value={newRowValues[fn] ?? ''}
                onChange={(e) => setNewRowValues((prev) => ({ ...prev, [fn]: e.target.value }))}
                className="w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-[#CBD5E1] rounded-md"
              />
            </div>
          ))}
          <div className="w-28">
            <label htmlFor="add-target" className="block text-[11px] text-[#475569] mb-1 truncate">
              {dataset.targetLabel}
            </label>
            <input
              id="add-target"
              type="number"
              step="any"
              placeholder={dataset.task === 'classification' ? '0 或 1' : stats.targetMean.toFixed(1)}
              value={newTargetValue}
              onChange={(e) => setNewTargetValue(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-[#CBD5E1] rounded-md"
            />
          </div>
          <button
            type="submit"
            className="inline-flex items-center gap-1 px-3.5 py-1.5 text-xs font-medium text-white bg-[#0F172A] hover:bg-[#1E293B] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer h-[30px]"
          >
            <Plus className="w-3.5 h-3.5" aria-hidden="true" />
            <span>新增樣本</span>
          </button>
        </form>

        {/* Data Rows */}
        <div className="overflow-x-auto max-h-[380px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 bg-white border-b border-[#E2E8F0] text-[#64748B]">
              <tr>
                <th className="py-2 pr-4 font-medium">ID</th>
                {dataset.featureNames.map((fn) => (
                  <th key={fn} className="py-2 px-3 font-medium text-right">
                    {fn}
                  </th>
                ))}
                <th className="py-2 px-3 font-medium text-right">{dataset.targetLabel}</th>
                <th className="py-2 pl-3 font-medium text-right">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {filteredPoints.slice(0, 80).map((pt) => (
                <tr key={pt.id} className="hover:bg-[#F8FAFC]">
                  <td className="py-2 pr-4 font-mono text-[#64748B]">{pt.id}</td>
                  {dataset.featureNames.map((fn) => (
                    <td
                      key={fn}
                      className="py-2 px-3 font-mono tabular-nums text-right text-[#0F172A]"
                    >
                      {(pt.features[fn] ?? 0).toFixed(3)}
                    </td>
                  ))}
                  <td className="py-2 px-3 font-mono tabular-nums text-right font-semibold text-[#0284C7]">
                    {dataset.task === 'classification' ? pt.target : pt.target.toFixed(2)}
                  </td>
                  <td className="py-2 pl-3 text-right">
                    <button
                      type="button"
                      onClick={() => onDeletePoint(pt.id)}
                      disabled={dataset.points.length <= 12}
                      title="刪除此筆樣本"
                      className="inline-flex items-center justify-center p-1 text-[#64748B] hover:text-[#DC2626] disabled:opacity-30 cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {filteredPoints.length > 80 && (
            <div className="pt-3 text-center text-xs text-[#64748B]">
              僅顯示前 80 筆樣本（共 {filteredPoints.length} 筆符合搜尋條件）
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
