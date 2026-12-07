import React from 'react';
import { BrainCircuit } from 'lucide-react';

export type ActiveTab = 'lab' | 'catalog' | 'evaluation' | 'data';

interface HeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  onOpenAiPanel: () => void;
}

const NAV_ITEMS: { id: ActiveTab; label: string }[] = [
  { id: 'lab', label: '互動實驗室' },
  { id: 'catalog', label: '模型圖鑑' },
  { id: 'evaluation', label: '效能評估' },
  { id: 'data', label: '數據工作台' },
];

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onTabChange,
  onOpenAiPanel,
}) => {
  return (
    <header className="sticky top-0 z-30 bg-[#FFFFFF]/95 backdrop-blur-sm border-b border-[#E2E8F0]">
      <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
        {/* Zone 1: Single-line Brand Wordmark */}
        <button
          type="button"
          onClick={() => onTabChange('lab')}
          className="text-lg font-bold tracking-tight text-[#0F172A] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#0284C7] rounded-sm"
        >
          SupervisedLab
        </button>

        {/* Zone 2: 4 single-line navigation links */}
        <nav
          aria-label="主導覽列"
          className="flex items-center gap-6 md:gap-8 overflow-x-auto no-scrollbar"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`relative py-5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#0284C7] ${
                  isActive
                    ? 'text-[#0284C7]'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute bottom-0 left-0 right-0 h-0.5 bg-[#0284C7]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 primary action */}
        <div className="shrink-0">
          <button
            type="button"
            onClick={onOpenAiPanel}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#0284C7]"
          >
            <BrainCircuit className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>AI 邏輯解析</span>
          </button>
        </div>
      </div>
    </header>
  );
};
