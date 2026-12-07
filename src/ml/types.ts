export type TaskType = 'classification' | 'regression';

export type ModelId =
  | 'logistic'
  | 'knn'
  | 'decision_tree'
  | 'random_forest'
  | 'rbf_svm'
  | 'poly_ridge';

export interface DataPoint {
  id: string;
  features: Record<string, number>;
  target: number; // 0 or 1 for binary classification; continuous float for regression
  isCustom?: boolean;
}

export interface DatasetStats {
  count: number;
  featureMeans: Record<string, number>;
  featureStds: Record<string, number>;
  featureMins: Record<string, number>;
  featureMaxs: Record<string, number>;
  featureCorrelations: Record<string, number>; // Pearson correlation with target
  targetMin: number;
  targetMax: number;
  targetMean: number;
  classBalance?: { class0: number; class1: number };
}

export interface Dataset {
  id: string;
  name: string;
  subtitle: string;
  task: TaskType;
  description: string;
  featureNames: string[];
  featureLabels: Record<string, string>;
  targetLabel: string;
  classLabels?: [string, string];
  defaultXFeature: string;
  defaultYFeature: string;
  isSynthetic: boolean;
  points: DataPoint[];
}

export interface HyperparameterDef {
  key: string;
  label: string;
  symbol: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  unit?: string;
  description: string;
  format?: (val: number) => string;
}

export interface ModelMetadata {
  id: ModelId;
  name: string;
  englishName: string;
  supportedTasks: TaskType[];
  summary: string;
  formula: string;
  formulaCaption: string;
  intuition: string;
  bestFor: string[];
  caveats: string[];
  scalingSensitive: boolean;
  hyperparameters: HyperparameterDef[];
}

export type HyperparameterValues = Record<string, number>;

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface ROCPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface ComplexityCurvePoint {
  paramLabel: string;
  paramValue: number;
  trainScore: number;
  testScore: number;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number; // normalized 0..1
  direction?: 'positive' | 'negative' | 'neutral';
}

export interface LossHistoryPoint {
  step: number;
  trainLoss: number;
  testLoss: number;
}

export interface RegressionCurvePoint {
  x: number;
  yPred: number;
}

export interface DecisionGrid {
  resolution: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  // Row-major [row * resolution + col], probability of class 1 (0..1) or predicted value
  values: number[];
}

export interface PointExplanation {
  predictedValue: number;
  probability?: number;
  predictedLabel?: string;
  reasoningSteps: string[];
  contributions: { label: string; value: number; impact: number }[];
}

export interface PointEvaluation {
  point: DataPoint;
  split: 'train' | 'test';
  predicted: number;
  probability?: number;
  residual?: number;
  correct?: boolean;
}

export interface TrainingResult {
  task: TaskType;
  modelId: ModelId;
  trainRatio: number;
  standardized: boolean;
  xFeature: string;
  yFeature: string;
  trainCount: number;
  testCount: number;
  // Classification metrics
  trainAccuracy?: number;
  testAccuracy?: number;
  precision?: number;
  recall?: number;
  f1Score?: number;
  rocAuc?: number;
  confusionMatrix?: ConfusionMatrix;
  rocCurve?: ROCPoint[];
  // Regression metrics
  trainR2?: number;
  testR2?: number;
  rmse?: number;
  mae?: number;
  mse?: number;
  regressionCurve?: RegressionCurvePoint[];
  // Shared diagnostics
  decisionGrid?: DecisionGrid;
  lossHistory: LossHistoryPoint[];
  complexityCurve: ComplexityCurvePoint[];
  featureImportance: FeatureImportanceItem[];
  pointEvaluations: PointEvaluation[];
  modelSummaryText: string;
  predictPoint: (features: Record<string, number>) => PointExplanation;
}

export interface AiDataAnalysisResponse {
  summary: string;
  dataQualityNotes: string[];
  featureInsights: string[];
  recommendedModel: string;
  recommendedSettings: string;
  learningTips: string[];
}

export interface AiPredictionExplanationResponse {
  headline: string;
  overfittingDiagnosis: string;
  modelLogicBreakdown: string[];
  pointReasoning: string;
  nextExperimentSuggestion: string;
}
