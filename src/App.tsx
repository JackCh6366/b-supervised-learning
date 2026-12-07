import { useEffect, useMemo, useState } from 'react';
import { ActiveTab, Header } from './components/Header';
import { LabWorkbench } from './components/LabWorkbench';
import { ModelCatalog } from './components/ModelCatalog';
import { EvaluationSuite } from './components/EvaluationSuite';
import { DatasetStudio } from './components/DatasetStudio';
import { AiDrawerTab, AiTutorDrawer, ChatMessage } from './components/AiTutorDrawer';
import { CanvasInteractionMode } from './components/VisualizationCanvas';
import {
  buildPresetDataset,
  computeDatasetStats,
} from './ml/datasets';
import { trainAndEvaluate } from './ml/engine';
import { getDefaultHyperparameters, getModelMetadata } from './ml/modelsCatalog';
import type {
  AiDataAnalysisResponse,
  AiPredictionExplanationResponse,
  DataPoint,
  Dataset,
  HyperparameterValues,
  ModelId,
  PointEvaluation,
  TaskType,
} from './ml/types';

function computeDefaultProbe(dataset: Dataset): Record<string, number> {
  const stats = computeDatasetStats(dataset);
  const probe: Record<string, number> = {};
  for (const fn of dataset.featureNames) {
    probe[fn] = stats.featureMeans[fn] ?? 0;
  }
  return probe;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('lab');
  const [noiseLevel, setNoiseLevel] = useState<number>(0.16);
  const [dataset, setDataset] = useState<Dataset>(() => buildPresetDataset('moons', 0.16));
  const [modelId, setModelId] = useState<ModelId>('rbf_svm');
  const [params, setParams] = useState<HyperparameterValues>(() =>
    getDefaultHyperparameters('rbf_svm')
  );
  const [trainRatio, setTrainRatio] = useState<number>(0.75);
  const [standardized, setStandardized] = useState<boolean>(true);
  const [xFeature, setXFeature] = useState<string>('x1');
  const [yFeature, setYFeature] = useState<string>('x2');
  const [probeFeatures, setProbeFeatures] = useState<Record<string, number>>(() =>
    computeDefaultProbe(buildPresetDataset('moons', 0.16))
  );
  const [interactionMode, setInteractionMode] = useState<CanvasInteractionMode>('probe');
  const [showResiduals, setShowResiduals] = useState<boolean>(true);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  // AI Drawer States
  const [aiOpen, setAiOpen] = useState<boolean>(false);
  const [aiTab, setAiTab] = useState<AiDrawerTab>('logic');
  const [dataAnalysis, setDataAnalysis] = useState<AiDataAnalysisResponse | null>(null);
  const [dataLoading, setDataLoading] = useState<boolean>(false);
  const [dataError, setDataError] = useState<string | null>(null);

  const [logicExplanation, setLogicExplanation] =
    useState<AiPredictionExplanationResponse | null>(null);
  const [logicLoading, setLogicLoading] = useState<boolean>(false);
  const [logicError, setLogicError] = useState<string | null>(null);

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatLoading, setChatLoading] = useState<boolean>(false);
  const [chatError, setChatError] = useState<string | null>(null);

  // Real-time training & evaluation whenever dataset, model, or hyperparameters change
  const result = useMemo(
    () =>
      trainAndEvaluate({
        dataset,
        modelId,
        params,
        trainRatio,
        standardized,
        xFeature,
        yFeature,
      }),
    [dataset, modelId, params, trainRatio, standardized, xFeature, yFeature]
  );

  const activeModelMeta = getModelMetadata(modelId);

  // Step-by-step playback effect
  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setParams((prev) => {
        const hp = activeModelMeta.hyperparameters[0];
        if (!hp) return prev;
        const cur = prev[hp.key] ?? hp.defaultValue;
        const next = cur + hp.step;
        return {
          ...prev,
          [hp.key]: next > hp.max ? hp.min : Number(next.toFixed(3)),
        };
      });
    }, 650);
    return () => window.clearInterval(timer);
  }, [activeModelMeta.hyperparameters, isPlaying]);

  const applyNewDataset = (next: Dataset) => {
    setIsPlaying(false);
    setDataset(next);
    setXFeature(next.defaultXFeature);
    setYFeature(next.defaultYFeature);
    setProbeFeatures(computeDefaultProbe(next));
    setDataAnalysis(null);
    setLogicExplanation(null);

    // Ensure model supports the dataset task
    const meta = getModelMetadata(modelId);
    if (!meta.supportedTasks.includes(next.task)) {
      const fallbackModel: ModelId =
        next.task === 'classification' ? 'rbf_svm' : 'poly_ridge';
      setModelId(fallbackModel);
      setParams(getDefaultHyperparameters(fallbackModel));
    }
  };

  const handleDatasetChange = (id: string) => {
    const next = buildPresetDataset(id, noiseLevel);
    applyNewDataset(next);
  };

  const handleNoiseChange = (nextNoise: number) => {
    setNoiseLevel(nextNoise);
    if (dataset.isSynthetic) {
      const customPts = dataset.points.filter((p) => p.isCustom);
      const rebuilt = buildPresetDataset(dataset.id, nextNoise);
      setDataset({
        ...rebuilt,
        points: [...rebuilt.points, ...customPts],
      });
    }
  };

  const handleModelChange = (nextModel: ModelId) => {
    setIsPlaying(false);
    setModelId(nextModel);
    setParams(getDefaultHyperparameters(nextModel));
    setLogicExplanation(null);
  };

  const handleParamChange = (key: string, value: number) => {
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleStepForward = () => {
    const hp = activeModelMeta.hyperparameters[0];
    if (!hp) return;
    const cur = params[hp.key] ?? hp.defaultValue;
    const next = cur + hp.step;
    handleParamChange(hp.key, next > hp.max ? hp.min : Number(next.toFixed(3)));
  };

  const handleProbeSelect = (xVal: number, yVal: number) => {
    setProbeFeatures((prev) => ({
      ...prev,
      [xFeature]: Number(xVal.toFixed(3)),
      ...(dataset.task === 'classification' ? { [yFeature]: Number(yVal.toFixed(3)) } : {}),
    }));
  };

  const handleAddCanvasPoint = (xVal: number, yVal: number, target: number) => {
    const base = computeDefaultProbe(dataset);
    const features: Record<string, number> = {
      ...base,
      [xFeature]: Number(xVal.toFixed(3)),
      ...(dataset.task === 'classification' ? { [yFeature]: Number(yVal.toFixed(3)) } : {}),
    };
    const newPt: DataPoint = {
      id: `pt-${Date.now().toString().slice(-4)}`,
      features,
      target: dataset.task === 'classification' ? target : Number(target.toFixed(2)),
      isCustom: true,
    };
    setDataset((prev) => ({ ...prev, points: [...prev.points, newPt] }));
  };

  const handleResetCustomPoints = () => {
    setDataset((prev) => ({
      ...prev,
      points: prev.points.filter((p) => !p.isCustom),
    }));
  };

  const handleDeletePoint = (pointId: string) => {
    setDataset((prev) => ({
      ...prev,
      points: prev.points.filter((p) => p.id !== pointId),
    }));
  };

  const handleAddManualPoint = (pt: DataPoint) => {
    setDataset((prev) => ({ ...prev, points: [...prev.points, pt] }));
  };

  const handleSelectModelFromCatalog = (nextModel: ModelId, targetTask: TaskType) => {
    if (dataset.task !== targetTask) {
      const targetDsId = targetTask === 'classification' ? 'moons' : 'sinusoidal';
      const nextDs = buildPresetDataset(targetDsId, noiseLevel);
      setDataset(nextDs);
      setXFeature(nextDs.defaultXFeature);
      setYFeature(nextDs.defaultYFeature);
      setProbeFeatures(computeDefaultProbe(nextDs));
    }
    setModelId(nextModel);
    setParams(getDefaultHyperparameters(nextModel));
    setActiveTab('lab');
  };

  // --- AI API Integrations ---
  const parseApiResponse = async (res: Response, fallbackError: string) => {
    const text = await res.text();
    let parsed: Record<string, unknown> | null = null;
    try {
      parsed = text ? (JSON.parse(text) as Record<string, unknown>) : null;
    } catch {
      parsed = null;
    }
    if (!res.ok) {
      const msg =
        (parsed && typeof parsed.error === 'string' && parsed.error) ||
        (text.trim().startsWith('<')
          ? '伺服器正在暖機或暫時無法連線，請稍候再點擊重試。'
          : fallbackError);
      throw new Error(msg);
    }
    if (!parsed) {
      throw new Error(fallbackError);
    }
    return parsed;
  };

  const triggerDataAnalysis = async () => {
    setAiOpen(true);
    setAiTab('data');
    setDataLoading(true);
    setDataError(null);
    try {
      const stats = computeDatasetStats(dataset);
      const res = await fetch('/api/ai/analyze-data', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetName: dataset.name,
          task: dataset.task,
          description: dataset.description,
          featureLabels: dataset.featureLabels,
          stats,
          sampleRows: dataset.points.slice(0, 6),
        }),
      });
      const json = await parseApiResponse(res, '數據診斷失敗');
      setDataAnalysis(json as unknown as AiDataAnalysisResponse);
    } catch (err) {
      setDataError(err instanceof Error ? err.message : '分析失敗');
    } finally {
      setDataLoading(false);
    }
  };

  const triggerLogicExplanation = async (overrideFeatures?: Record<string, number>) => {
    const activeSample = overrideFeatures ?? probeFeatures;
    const localBreakdown = result.predictPoint(activeSample);

    setAiOpen(true);
    setAiTab('logic');
    setLogicLoading(true);
    setLogicError(null);

    try {
      const metrics =
        dataset.task === 'classification'
          ? {
              trainAccuracy: result.trainAccuracy,
              testAccuracy: result.testAccuracy,
              precision: result.precision,
              recall: result.recall,
              f1Score: result.f1Score,
              rocAuc: result.rocAuc,
            }
          : {
              trainR2: result.trainR2,
              testR2: result.testR2,
              rmse: result.rmse,
              mae: result.mae,
            };

      const res = await fetch('/api/ai/explain-prediction', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetName: dataset.name,
          task: dataset.task,
          modelName: `${activeModelMeta.name} (${activeModelMeta.englishName})`,
          hyperparameters: params,
          standardized,
          metrics,
          featureImportance: result.featureImportance,
          selectedPoint: {
            features: activeSample,
            localBreakdown,
          },
        }),
      });
      const json = await parseApiResponse(res, '邏輯解析失敗');
      setLogicExplanation(json as unknown as AiPredictionExplanationResponse);
    } catch (err) {
      setLogicError(err instanceof Error ? err.message : '解析失敗');
    } finally {
      setLogicLoading(false);
    }
  };

  const handleInspectTestPoint = (ev: PointEvaluation) => {
    setProbeFeatures(ev.point.features);
    triggerLogicExplanation(ev.point.features);
  };

  const handleSendChat = async (question: string) => {
    const nextHistory: ChatMessage[] = [...chatMessages, { role: 'user', text: question }];
    setChatMessages(nextHistory);
    setChatLoading(true);
    setChatError(null);

    try {
      const res = await fetch('/api/ai/tutor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          history: nextHistory,
          experimentContext: {
            datasetName: dataset.name,
            task: dataset.task,
            modelName: activeModelMeta.name,
            hyperparameters: params,
            standardized,
            trainRatio,
            metrics:
              dataset.task === 'classification'
                ? {
                    trainAccuracy: result.trainAccuracy,
                    testAccuracy: result.testAccuracy,
                    f1Score: result.f1Score,
                    rocAuc: result.rocAuc,
                  }
                : {
                    trainR2: result.trainR2,
                    testR2: result.testR2,
                    rmse: result.rmse,
                  },
            probeFeatures,
            probePrediction: result.predictPoint(probeFeatures),
          },
        }),
      });
      const json = await parseApiResponse(res, '回覆失敗');
      setChatMessages((prev) => [
        ...prev,
        { role: 'assistant', text: String(json.reply ?? '') },
      ]);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : '發送失敗');
    } finally {
      setChatLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onOpenAiPanel={() => {
          setAiOpen(true);
          if (!logicExplanation && !logicLoading) {
            triggerLogicExplanation();
          }
        }}
      />

      <main className="flex-1">
        {activeTab === 'lab' && (
          <LabWorkbench
            dataset={dataset}
            modelId={modelId}
            params={params}
            trainRatio={trainRatio}
            noiseLevel={noiseLevel}
            standardized={standardized}
            xFeature={xFeature}
            yFeature={yFeature}
            result={result}
            probeFeatures={probeFeatures}
            interactionMode={interactionMode}
            showResiduals={showResiduals}
            isPlaying={isPlaying}
            onDatasetChange={handleDatasetChange}
            onModelChange={handleModelChange}
            onParamChange={handleParamChange}
            onResetParams={() => setParams(getDefaultHyperparameters(modelId))}
            onTrainRatioChange={setTrainRatio}
            onNoiseChange={handleNoiseChange}
            onStandardizedChange={setStandardized}
            onAxisChange={(axis, feat) =>
              axis === 'x' ? setXFeature(feat) : setYFeature(feat)
            }
            onModeChange={setInteractionMode}
            onProbeSelect={handleProbeSelect}
            onAddPoint={handleAddCanvasPoint}
            onResetCustomPoints={handleResetCustomPoints}
            onToggleResiduals={() => setShowResiduals((v) => !v)}
            onTogglePlay={() => setIsPlaying((v) => !v)}
            onStepForward={handleStepForward}
            onRequestAiExplain={() => triggerLogicExplanation()}
          />
        )}

        {activeTab === 'catalog' && (
          <ModelCatalog onSelectModelForLab={handleSelectModelFromCatalog} />
        )}

        {activeTab === 'evaluation' && (
          <EvaluationSuite
            dataset={dataset}
            result={result}
            onInspectPointWithAi={handleInspectTestPoint}
          />
        )}

        {activeTab === 'data' && (
          <DatasetStudio
            dataset={dataset}
            onReplaceDataset={applyNewDataset}
            onDeletePoint={handleDeletePoint}
            onAddManualPoint={handleAddManualPoint}
            onRequestAiDataAnalysis={triggerDataAnalysis}
          />
        )}
      </main>

      <footer className="border-t border-[#E2E8F0] bg-white py-5 px-6 text-xs text-[#64748B]">
        <div className="max-w-[1440px] mx-auto flex flex-col sm:flex-row items-center justify-between gap-3">
          <span>SupervisedLab · 監督式學習互動實驗與模型邏輯教學平台</span>
          <div className="flex items-center gap-5">
            <button
              type="button"
              onClick={() => setActiveTab('catalog')}
              className="hover:text-[#0F172A] cursor-pointer"
            >
              模型圖鑑
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('data')}
              className="hover:text-[#0F172A] cursor-pointer"
            >
              匯入自訂 CSV
            </button>
            <button
              type="button"
              onClick={() => {
                setAiOpen(true);
                setAiTab('chat');
              }}
              className="hover:text-[#0F172A] cursor-pointer"
            >
              詢問 AI 導師
            </button>
          </div>
        </div>
      </footer>

      <AiTutorDrawer
        isOpen={aiOpen}
        activeTab={aiTab}
        onTabChange={setAiTab}
        onClose={() => setAiOpen(false)}
        datasetName={dataset.name}
        modelName={activeModelMeta.name}
        dataAnalysis={dataAnalysis}
        dataLoading={dataLoading}
        dataError={dataError}
        onRunDataAnalysis={triggerDataAnalysis}
        logicExplanation={logicExplanation}
        logicLoading={logicLoading}
        logicError={logicError}
        onRunLogicExplanation={() => triggerLogicExplanation()}
        chatMessages={chatMessages}
        chatLoading={chatLoading}
        chatError={chatError}
        onSendChat={handleSendChat}
      />
    </div>
  );
}
