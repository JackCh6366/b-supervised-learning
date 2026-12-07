import React, { useState } from 'react';
import {
  BrainCircuit,
  Loader2,
  Send,
  X,
} from 'lucide-react';
import type {
  AiDataAnalysisResponse,
  AiPredictionExplanationResponse,
} from '../ml/types';

export type AiDrawerTab = 'data' | 'logic' | 'chat';

export interface ChatMessage {
  role: 'user' | 'assistant';
  text: string;
}

interface AiTutorDrawerProps {
  isOpen: boolean;
  activeTab: AiDrawerTab;
  onTabChange: (tab: AiDrawerTab) => void;
  onClose: () => void;
  datasetName: string;
  modelName: string;
  // Data Analysis state
  dataAnalysis: AiDataAnalysisResponse | null;
  dataLoading: boolean;
  dataError: string | null;
  onRunDataAnalysis: () => void;
  // Prediction Logic state
  logicExplanation: AiPredictionExplanationResponse | null;
  logicLoading: boolean;
  logicError: string | null;
  onRunLogicExplanation: () => void;
  // Chat state
  chatMessages: ChatMessage[];
  chatLoading: boolean;
  chatError: string | null;
  onSendChat: (question: string) => void;
}

const SUGGESTED_QUESTIONS = [
  '目前的訓練與測試分數落差代表什麼？該如何調整超參數？',
  '開啟特徵標準化對這個演算法有什麼實質影響？',
  '這個模型目前的決策邊界是如何產生的？',
];

export const AiTutorDrawer: React.FC<AiTutorDrawerProps> = ({
  isOpen,
  activeTab,
  onTabChange,
  onClose,
  datasetName,
  modelName,
  dataAnalysis,
  dataLoading,
  dataError,
  onRunDataAnalysis,
  logicExplanation,
  logicLoading,
  logicError,
  onRunLogicExplanation,
  chatMessages,
  chatLoading,
  chatError,
  onSendChat,
}) => {
  const [inputQuestion, setInputQuestion] = useState('');

  if (!isOpen) return null;

  const handleChatSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputQuestion.trim();
    if (!trimmed || chatLoading) return;
    onSendChat(trimmed);
    setInputQuestion('');
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-[#0F172A]/25 backdrop-blur-[1px]">
      <div
        role="dialog"
        aria-label="AI 監督式學習導師與解析面板"
        className="w-full max-w-xl bg-white h-full border-l border-[#E2E8F0] shadow-2xl flex flex-col"
      >
        {/* Header */}
        <div className="px-6 py-4 border-b border-[#E2E8F0] flex items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <BrainCircuit className="w-4 h-4 text-[#0284C7]" aria-hidden="true" />
              <h2 className="text-base font-bold text-[#0F172A]">AI 數據分析與邏輯導師</h2>
            </div>
            <p className="text-xs text-[#64748B] mt-0.5">
              即時綁定：{datasetName} · {modelName}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉面板"
            className="p-2 text-[#64748B] hover:text-[#0F172A] hover:bg-[#F1F5F9] rounded-lg transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Segmented Sub-tabs */}
        <div className="px-6 py-3 border-b border-[#F1F5F9] bg-[#F8FAFC]">
          <div className="grid grid-cols-3 gap-1 p-1 bg-[#E2E8F0]/70 rounded-lg">
            {[
              { id: 'logic', label: '預測邏輯解析' },
              { id: 'data', label: '整理數據診斷' },
              { id: 'chat', label: '互動引導問答' },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => onTabChange(t.id as AiDrawerTab)}
                className={`py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === t.id
                    ? 'bg-white text-[#0F172A] shadow-sm'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        {/* Body Content */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
          {/* Tab 1: Prediction Logic Explanation */}
          {activeTab === 'logic' && (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <p className="text-xs text-[#475569] leading-relaxed">
                  依據目前模型超參數、訓練/測試指標與選定探針座標，逐層解釋模型預測背後的數學與幾何邏輯。
                </p>
                <button
                  type="button"
                  onClick={onRunLogicExplanation}
                  disabled={logicLoading}
                  className="px-3.5 py-2 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {logicLoading ? '解析中...' : '重新解析現況'}
                </button>
              </div>

              {logicError && (
                <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs rounded-lg p-3.5">
                  {logicError}
                </div>
              )}

              {logicLoading && (
                <div className="py-12 flex flex-col items-center justify-center gap-2 text-xs text-[#64748B]">
                  <Loader2 className="w-5 h-5 animate-spin text-[#0284C7]" />
                  <span>正在分析模型決策邊界與樣本歸因...</span>
                </div>
              )}

              {!logicLoading && !logicExplanation && !logicError && (
                <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-xl p-6 text-center space-y-3">
                  <p className="text-sm font-medium text-[#0F172A]">尚未產生本次調參的模型邏輯報告</p>
                  <p className="text-xs text-[#64748B]">
                    您可以在畫布點擊任意測試點後按下上方按鈕，或直接點擊下方按鈕立即剖析當前模型。
                  </p>
                  <button
                    type="button"
                    onClick={onRunLogicExplanation}
                    className="px-4 py-2 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] rounded-lg transition-colors cursor-pointer"
                  >
                    開始解析模型邏輯
                  </button>
                </div>
              )}

              {!logicLoading && logicExplanation && (
                <div className="space-y-4">
                  <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-xl p-4">
                    <div className="text-xs font-semibold text-[#0284C7] mb-1">診斷結論</div>
                    <div className="text-sm font-bold text-[#0F172A]">
                      {logicExplanation.headline}
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <h3 className="text-xs font-semibold text-[#0F172A]">偏差-變異與擬合狀態</h3>
                    <p className="text-xs text-[#334155] leading-relaxed">
                      {logicExplanation.overfittingDiagnosis}
                    </p>
                  </div>

                  <div className="space-y-2 pt-3 border-t border-[#F1F5F9]">
                    <h3 className="text-xs font-semibold text-[#0F172A]">演算法決策邏輯拆解</h3>
                    <ul className="space-y-2">
                      {logicExplanation.modelLogicBreakdown.map((step, i) => (
                        <li key={i} className="text-xs text-[#334155] leading-relaxed">
                          {i + 1}. {step}
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="space-y-1.5 pt-3 border-t border-[#F1F5F9]">
                    <h3 className="text-xs font-semibold text-[#0F172A]">選定探針樣本推論原因</h3>
                    <p className="text-xs text-[#334155] leading-relaxed">
                      {logicExplanation.pointReasoning}
                    </p>
                  </div>

                  <div className="bg-[#ECFDF5] border border-[#A7F3D0] rounded-xl p-4">
                    <div className="text-xs font-semibold text-[#047857] mb-1">建議下一步對照實驗</div>
                    <p className="text-xs text-[#065F46] leading-relaxed">
                      {logicExplanation.nextExperimentSuggestion}
                    </p>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Tab 2: Dataset Analysis */}
          {activeTab === 'data' && (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <p className="text-xs text-[#475569] leading-relaxed">
                  針對您整理或匯入的數據集統計摘要，提供資料品質檢查、特徵洞察與建模起手式建議。
                </p>
                <button
                  type="button"
                  onClick={onRunDataAnalysis}
                  disabled={dataLoading}
                  className="px-3.5 py-2 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {dataLoading ? '分析中...' : '分析目前數據集'}
                </button>
              </div>

              {dataError && (
                <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs rounded-lg p-3.5">
                  {dataError}
                </div>
              )}

              {dataLoading && (
                <div className="py-12 flex flex-col items-center justify-center gap-2 text-xs text-[#64748B]">
                  <Loader2 className="w-5 h-5 animate-spin text-[#0284C7]" />
                  <span>正在檢視特徵分佈與相關性結構...</span>
                </div>
              )}

              {!dataLoading && !dataAnalysis && !dataError && (
                <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-xl p-6 text-center space-y-3">
                  <p className="text-sm font-medium text-[#0F172A]">尚未產生數據集 AI 診斷</p>
                  <p className="text-xs text-[#64748B]">
                    點擊下方按鈕，AI 將掃描均值、標準差落差、目標相關性與類別平衡後提出專屬建議。
                  </p>
                  <button
                    type="button"
                    onClick={onRunDataAnalysis}
                    className="px-4 py-2 text-xs font-medium text-white bg-[#0284C7] hover:bg-[#0369A1] rounded-lg transition-colors cursor-pointer"
                  >
                    立即診斷數據集
                  </button>
                </div>
              )}

              {!dataLoading && dataAnalysis && (
                <div className="space-y-4">
                  <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-xl p-4">
                    <div className="text-xs font-semibold text-[#0284C7] mb-1">數據結構總評</div>
                    <p className="text-xs text-[#0F172A] leading-relaxed">{dataAnalysis.summary}</p>
                  </div>

                  <div className="space-y-1.5">
                    <h3 className="text-xs font-semibold text-[#0F172A]">前處理與品質觀察</h3>
                    <ul className="space-y-1.5">
                      {dataAnalysis.dataQualityNotes.map((n, i) => (
                        <li key={i} className="text-xs text-[#334155] leading-relaxed">
                          · {n}
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="space-y-1.5 pt-3 border-t border-[#F1F5F9]">
                    <h3 className="text-xs font-semibold text-[#0F172A]">特徵關係洞察</h3>
                    <ul className="space-y-1.5">
                      {dataAnalysis.featureInsights.map((f, i) => (
                        <li key={i} className="text-xs text-[#334155] leading-relaxed">
                          · {f}
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="bg-[#EFF6FF] border border-[#BFDBFE] rounded-xl p-4 space-y-1.5">
                    <div className="text-xs font-semibold text-[#1D4ED8]">推薦起步模型與超參數</div>
                    <div className="text-xs font-bold text-[#0F172A]">
                      {dataAnalysis.recommendedModel}
                    </div>
                    <p className="text-xs text-[#1E3A8A] leading-relaxed">
                      {dataAnalysis.recommendedSettings}
                    </p>
                  </div>

                  <div className="space-y-1.5 pt-2">
                    <h3 className="text-xs font-semibold text-[#0F172A]">引導探索問題</h3>
                    <ul className="space-y-1.5">
                      {dataAnalysis.learningTips.map((tip, i) => (
                        <li key={i} className="text-xs text-[#475569] leading-relaxed">
                          {i + 1}. {tip}
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Tab 3: Interactive Q&A Chat */}
          {activeTab === 'chat' && (
            <div className="flex flex-col h-full min-h-[420px]">
              <div className="flex-1 space-y-3 pb-4">
                {chatMessages.length === 0 && (
                  <div className="space-y-3">
                    <p className="text-xs text-[#475569] leading-relaxed">
                      你可以針對目前畫面上正在運行的數據、模型公式、過擬合現象或任一超參數提問：
                    </p>
                    <div className="space-y-2">
                      {SUGGESTED_QUESTIONS.map((q) => (
                        <button
                          key={q}
                          type="button"
                          onClick={() => onSendChat(q)}
                          className="block w-full text-left px-3.5 py-2.5 text-xs text-[#0F172A] bg-[#F8FAFC] hover:bg-[#F1F5F9] border border-[#E2E8F0] rounded-lg transition-colors cursor-pointer"
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {chatMessages.map((msg, i) => (
                  <div
                    key={i}
                    className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
                  >
                    <div
                      className={`max-w-[88%] rounded-xl px-4 py-2.5 text-xs leading-relaxed whitespace-pre-wrap ${
                        msg.role === 'user'
                          ? 'bg-[#0284C7] text-white'
                          : 'bg-[#F8FAFC] border border-[#E2E8F0] text-[#0F172A]'
                      }`}
                    >
                      {msg.text}
                    </div>
                  </div>
                ))}

                {chatLoading && (
                  <div className="flex items-center gap-2 text-xs text-[#64748B]">
                    <Loader2 className="w-4 h-4 animate-spin text-[#0284C7]" />
                    <span>AI 導師思考回覆中...</span>
                  </div>
                )}

                {chatError && (
                  <div className="bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs rounded-lg p-3">
                    {chatError}
                  </div>
                )}
              </div>

              <form
                onSubmit={handleChatSubmit}
                className="pt-3 border-t border-[#E2E8F0] flex items-center gap-2"
              >
                <input
                  type="text"
                  value={inputQuestion}
                  onChange={(e) => setInputQuestion(e.target.value)}
                  placeholder="輸入關於當前模型或數據的問題..."
                  className="flex-1 px-3.5 py-2 text-xs bg-[#F8FAFC] border border-[#CBD5E1] rounded-lg focus:outline-2 focus:outline-[#0284C7]"
                />
                <button
                  type="submit"
                  disabled={!inputQuestion.trim() || chatLoading}
                  className="inline-flex items-center justify-center p-2 text-white bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-40 rounded-lg transition-colors cursor-pointer"
                  aria-label="傳送提問"
                >
                  <Send className="w-4 h-4" aria-hidden="true" />
                </button>
              </form>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
