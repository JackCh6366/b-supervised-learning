import React, { useState } from 'react';
import { ArrowRight, Check, AlertTriangle } from 'lucide-react';
import { MODELS_CATALOG } from '../ml/modelsCatalog';
import type { ModelId, TaskType } from '../ml/types';

interface ModelCatalogProps {
  onSelectModelForLab: (modelId: ModelId, targetTask: TaskType) => void;
}

export const ModelCatalog: React.FC<ModelCatalogProps> = ({ onSelectModelForLab }) => {
  const [taskFilter, setTaskFilter] = useState<'all' | TaskType>('all');

  const filtered = MODELS_CATALOG.filter((m) =>
    taskFilter === 'all' ? true : m.supportedTasks.includes(taskFilter)
  );

  return (
    <div className="max-w-[1200px] mx-auto px-6 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-[#E2E8F0]">
        <div className="space-y-2 max-w-2xl">
          <h1 className="text-2xl md:text-3xl font-bold text-[#0F172A] tracking-tight text-balance">
            監督式學習模型知識圖鑑
          </h1>
          <p className="text-sm md:text-base text-[#475569] leading-relaxed">
            系統性掌握六大核心演算法的數學原理、直覺幾何意義與關鍵超參數影響，並一鍵載入互動實驗室驗證理論。
          </p>
        </div>

        {/* Segmented Filter */}
        <div className="flex items-center gap-1 p-1 bg-[#F1F5F9] rounded-lg self-start shrink-0">
          {[
            { id: 'all', label: '全部模型' },
            { id: 'classification', label: '分類任務' },
            { id: 'regression', label: '迴歸任務' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setTaskFilter(tab.id as 'all' | TaskType)}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                taskFilter === tab.id
                  ? 'bg-white text-[#0F172A] shadow-sm'
                  : 'text-[#475569] hover:text-[#0F172A]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Editorial Grid of Models */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {filtered.map((model, idx) => (
          <article
            key={model.id}
            className="bg-white border border-[#E2E8F0] rounded-xl p-6 flex flex-col justify-between gap-5"
          >
            <div className="space-y-4">
              {/* Quiet text metadata kicker */}
              <div className="flex items-center justify-between text-xs text-[#64748B]">
                <span>
                  0{idx + 1}. {model.englishName}
                </span>
                <span>
                  {model.supportedTasks
                    .map((t) => (t === 'classification' ? '分類' : '迴歸'))
                    .join(' / ')}
                  {' · '}
                  {model.scalingSensitive ? '需特徵標準化' : '尺度不變'}
                </span>
              </div>

              <div>
                <h2 className="text-xl font-bold text-[#0F172A]">{model.name}</h2>
                <p className="mt-2 text-sm text-[#475569] leading-relaxed">{model.summary}</p>
              </div>

              {/* Mathematical Formulation Block */}
              <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg px-4 py-3">
                <div className="font-mono text-xs md:text-sm font-semibold text-[#0F172A] overflow-x-auto">
                  {model.formula}
                </div>
                <div className="mt-1 text-[11px] text-[#64748B]">{model.formulaCaption}</div>
              </div>

              {/* Intuition */}
              <div className="text-xs text-[#334155] leading-relaxed">
                <span className="font-semibold text-[#0F172A]">幾何直覺：</span>
                {model.intuition}
              </div>

              {/* Strengths & Caveats */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-[#F1F5F9]">
                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-[#047857]">適用優勢</div>
                  <ul className="space-y-1">
                    {model.bestFor.map((b) => (
                      <li key={b} className="flex items-start gap-1.5 text-xs text-[#475569]">
                        <Check className="w-3.5 h-3.5 text-[#059669] shrink-0 mt-0.5" aria-hidden="true" />
                        <span>{b}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-[#B45309]">使用限制</div>
                  <ul className="space-y-1">
                    {model.caveats.map((c) => (
                      <li key={c} className="flex items-start gap-1.5 text-xs text-[#475569]">
                        <AlertTriangle className="w-3.5 h-3.5 text-[#D97706] shrink-0 mt-0.5" aria-hidden="true" />
                        <span>{c}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Hyperparameter Cheat Sheet */}
              <div className="pt-2 border-t border-[#F1F5F9] space-y-1.5">
                <div className="text-xs font-semibold text-[#0F172A]">核心超參數指南</div>
                <div className="space-y-1">
                  {model.hyperparameters.map((hp) => (
                    <div key={hp.key} className="text-xs text-[#475569]">
                      <span className="font-mono font-medium text-[#0284C7]">{hp.symbol}</span>{' '}
                      <span className="font-medium text-[#0F172A]">({hp.label})：</span>
                      {hp.description}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Action buttons */}
            <div className="pt-3 border-t border-[#F1F5F9] flex flex-wrap items-center gap-2">
              {model.supportedTasks.map((task) => (
                <button
                  key={task}
                  type="button"
                  onClick={() => onSelectModelForLab(model.id, task)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>
                    在實驗室實測（{task === 'classification' ? '分類模式' : '迴歸模式'}）
                  </span>
                  <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              ))}
            </div>
          </article>
        ))}
      </div>
    </div>
  );
};
