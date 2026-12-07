import { createSeededRng } from './datasets';
import type {
  ComplexityCurvePoint,
  ConfusionMatrix,
  DataPoint,
  Dataset,
  DecisionGrid,
  FeatureImportanceItem,
  HyperparameterValues,
  LossHistoryPoint,
  ModelId,
  PointEvaluation,
  PointExplanation,
  ROCPoint,
  RegressionCurvePoint,
  TrainingResult,
} from './types';

interface Scaler {
  means: number[];
  stds: number[];
}

function fitScaler(X: number[][], enabled: boolean): Scaler {
  const d = X[0]?.length ?? 0;
  if (!enabled || X.length === 0) {
    return {
      means: new Array(d).fill(0),
      stds: new Array(d).fill(1),
    };
  }
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);
  for (let j = 0; j < d; j++) {
    let sum = 0;
    for (let i = 0; i < X.length; i++) sum += X[i][j];
    const mean = sum / X.length;
    let varSum = 0;
    for (let i = 0; i < X.length; i++) varSum += (X[i][j] - mean) ** 2;
    const std = Math.sqrt(varSum / X.length);
    means[j] = mean;
    stds[j] = std > 1e-8 ? std : 1;
  }
  return { means, stds };
}

function transformVec(v: number[], scaler: Scaler): number[] {
  return v.map((val, j) => (val - scaler.means[j]) / scaler.stds[j]);
}

function sigmoid(z: number): number {
  const clamped = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-clamped));
}

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > maxVal) {
        maxVal = Math.abs(M[r][col]);
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const diag = Math.abs(M[col][col]) < 1e-10 ? 1e-10 : M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= diag;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

interface TrainedModel {
  predictProbOrValue: (rawVec: number[]) => number;
  explain: (rawVec: number[], featureNames: string[], featureLabels: Record<string, string>, classLabels?: [string, string]) => PointExplanation;
  featureImportance: number[];
  lossHistory: LossHistoryPoint[];
  summaryText: string;
}

// 1. Logistic Regression
function trainLogisticRegression(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  scaler: Scaler,
  params: HyperparameterValues
): TrainedModel {
  const n = trainX.length;
  const d = trainX[0]?.length ?? 1;
  const cReg = Math.max(0.05, params.cReg ?? 1.5);
  const lr = Math.max(0.01, params.learningRate ?? 0.45);
  const epochs = Math.max(10, Math.round(params.epochs ?? 120));
  const lambda = 1 / (cReg * Math.max(1, n));

  const Xs = trainX.map((v) => transformVec(v, scaler));
  const XtestS = testX.map((v) => transformVec(v, scaler));
  const w = new Array(d).fill(0);
  let b = 0;

  const lossHistory: LossHistoryPoint[] = [];
  const sampleEvery = Math.max(1, Math.floor(epochs / 20));

  const computeBce = (mat: number[][], labels: number[]) => {
    if (mat.length === 0) return 0;
    let loss = 0;
    for (let i = 0; i < mat.length; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * mat[i][j];
      const p = Math.min(1 - 1e-7, Math.max(1e-7, sigmoid(z)));
      loss += -(labels[i] * Math.log(p) + (1 - labels[i]) * Math.log(1 - p));
    }
    return loss / mat.length;
  };

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = b;
      for (let j = 0; j < d; j++) z += w[j] * Xs[i][j];
      const err = sigmoid(z) - trainY[i];
      for (let j = 0; j < d; j++) gradW[j] += err * Xs[i][j];
      gradB += err;
    }

    for (let j = 0; j < d; j++) {
      w[j] -= lr * (gradW[j] / n + lambda * w[j]);
    }
    b -= lr * (gradB / n);

    if (epoch === 1 || epoch % sampleEvery === 0 || epoch === epochs) {
      lossHistory.push({
        step: epoch,
        trainLoss: Number(computeBce(Xs, trainY).toFixed(4)),
        testLoss: Number(computeBce(XtestS, testY).toFixed(4)),
      });
    }
  }

  const predictProb = (rawVec: number[]) => {
    const xs = transformVec(rawVec, scaler);
    let z = b;
    for (let j = 0; j < d; j++) z += w[j] * xs[j];
    return sigmoid(z);
  };

  const absWeights = w.map((v) => Math.abs(v));
  const maxW = Math.max(1e-8, ...absWeights);

  return {
    predictProbOrValue: predictProb,
    featureImportance: absWeights.map((v) => v / maxW),
    lossHistory,
    summaryText: `經 ${epochs} 輪梯度下降收斂，截距項 b = ${b.toFixed(3)}，權重 L2 範數 = ${Math.sqrt(w.reduce((s, v) => s + v * v, 0)).toFixed(3)}。`,
    explain: (rawVec, featureNames, featureLabels, classLabels) => {
      const xs = transformVec(rawVec, scaler);
      let z = b;
      const contributions = featureNames.map((fn, j) => {
        const contrib = w[j] * xs[j];
        z += contrib;
        return {
          label: featureLabels[fn] ?? fn,
          value: Number(rawVec[j].toFixed(3)),
          impact: Number(contrib.toFixed(3)),
        };
      });
      const prob = sigmoid(z);
      const predClass = prob >= 0.5 ? 1 : 0;
      const labelStr = classLabels ? classLabels[predClass] : `類別 ${predClass}`;
      return {
        predictedValue: predClass,
        probability: prob,
        predictedLabel: labelStr,
        contributions: contributions.sort((a, c) => Math.abs(c.impact) - Math.abs(a.impact)),
        reasoningSteps: [
          `線性對數勝算 z = ${b.toFixed(2)} + Σ(wⱼ·xⱼ) = ${z.toFixed(3)}`,
          `經 Sigmoid 函數轉換機率 P(y=1) = ${(prob * 100).toFixed(1)}%`,
          `因${prob >= 0.5 ? '高於' : '低於'} 50% 決策門檻，判定為「${labelStr}」`,
        ],
      };
    },
  };
}

// 2. K-Nearest Neighbors
function trainKNN(
  trainX: number[][],
  trainY: number[],
  scaler: Scaler,
  params: HyperparameterValues,
  isClassification: boolean
): TrainedModel {
  const k = Math.max(1, Math.min(trainX.length, Math.round(params.k ?? 5)));
  const weighted = (params.distanceWeighted ?? 1) >= 0.5;
  const pNorm = Math.max(1, Math.round(params.pNorm ?? 2));
  const Xs = trainX.map((v) => transformVec(v, scaler));

  const distance = (a: number[], b: number[]) => {
    let sum = 0;
    for (let j = 0; j < a.length; j++) {
      sum += Math.pow(Math.abs(a[j] - b[j]), pNorm);
    }
    return Math.pow(sum, 1 / pNorm);
  };

  const queryNeighbors = (rawVec: number[]) => {
    const xs = transformVec(rawVec, scaler);
    const dists = Xs.map((row, idx) => ({
      idx,
      dist: distance(xs, row),
      y: trainY[idx],
    }));
    dists.sort((a, b) => a.dist - b.dist);
    return dists.slice(0, k);
  };

  const predictProbOrValue = (rawVec: number[]) => {
    const neighbors = queryNeighbors(rawVec);
    let num = 0;
    let den = 0;
    for (const nb of neighbors) {
      const w = weighted ? 1 / (nb.dist + 1e-4) : 1;
      num += w * nb.y;
      den += w;
    }
    return den > 0 ? num / den : 0;
  };

  // Permutation-style variance importance proxy across feature axes
  const d = trainX[0]?.length ?? 1;
  const featureImportance = new Array(d).fill(1 / Math.max(1, d));
  if (Xs.length > 4) {
    const spreads = new Array(d).fill(0);
    for (let j = 0; j < d; j++) {
      let c0 = 0;
      let n0 = 0;
      let c1 = 0;
      let n1 = 0;
      for (let i = 0; i < Xs.length; i++) {
        if (isClassification ? trainY[i] >= 0.5 : trainY[i] >= trainY.reduce((a, b) => a + b, 0) / trainY.length) {
          c1 += Xs[i][j];
          n1++;
        } else {
          c0 += Xs[i][j];
          n0++;
        }
      }
      spreads[j] = Math.abs((n1 ? c1 / n1 : 0) - (n0 ? c0 / n0 : 0));
    }
    const maxS = Math.max(1e-8, ...spreads);
    for (let j = 0; j < d; j++) featureImportance[j] = spreads[j] / maxS;
  }

  return {
    predictProbOrValue,
    featureImportance,
    lossHistory: [],
    summaryText: `惰性學習模型已索引 ${trainX.length} 筆訓練樣本，查詢時搜尋距離最近之 K=${k} 個鄰居（${weighted ? '距離反比加權' : '等權重投票'}）。`,
    explain: (rawVec, featureNames, featureLabels, classLabels) => {
      const neighbors = queryNeighbors(rawVec);
      const predVal = predictProbOrValue(rawVec);
      const xs = transformVec(rawVec, scaler);
      const meanNeighbor = new Array(featureNames.length).fill(0);
      for (const nb of neighbors) {
        for (let j = 0; j < featureNames.length; j++) {
          meanNeighbor[j] += Xs[nb.idx][j] / neighbors.length;
        }
      }
      const contributions = featureNames.map((fn, j) => ({
        label: featureLabels[fn] ?? fn,
        value: Number(rawVec[j].toFixed(3)),
        impact: Number((-(Math.abs(xs[j] - meanNeighbor[j]))).toFixed(3)),
      }));

      const top3 = neighbors
        .slice(0, 3)
        .map(
          (nb, idx) =>
            `第 ${idx + 1} 近鄰 #${nb.idx + 1}：距離 d=${nb.dist.toFixed(3)}，目標值=${isClassification ? (nb.y >= 0.5 ? 1 : 0) : nb.y.toFixed(1)}`
        );

      if (isClassification) {
        const predClass = predVal >= 0.5 ? 1 : 0;
        const labelStr = classLabels ? classLabels[predClass] : `類別 ${predClass}`;
        return {
          predictedValue: predClass,
          probability: predVal,
          predictedLabel: labelStr,
          contributions,
          reasoningSteps: [
            `搜尋最近 ${k} 個鄰居並以${weighted ? ' 1/d 距離加權' : '多數決'}計算正類機率 = ${(predVal * 100).toFixed(1)}%`,
            ...top3,
          ],
        };
      }

      return {
        predictedValue: predVal,
        contributions,
        reasoningSteps: [
          `取最近 ${k} 個訓練鄰居之${weighted ? '距離加權平均' : '算術平均'}，預測值 = ${predVal.toFixed(2)}`,
          ...top3,
        ],
      };
    },
  };
}

// 3. CART Decision Tree
interface TreeNode {
  isLeaf: boolean;
  prediction: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  samples: number;
}

function buildCartTree(
  X: number[][],
  y: number[],
  indices: number[],
  featureCandidates: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  isClassification: boolean,
  importances: number[],
  rng: () => number
): TreeNode {
  const n = indices.length;
  let sum = 0;
  for (const idx of indices) sum += y[idx];
  const meanVal = n > 0 ? sum / n : 0;

  if (depth >= maxDepth || n < minSamplesLeaf * 2) {
    return { isLeaf: true, prediction: meanVal, samples: n };
  }

  const impurity = (arrIdx: number[]) => {
    const len = arrIdx.length;
    if (len === 0) return 0;
    let s = 0;
    for (const idx of arrIdx) s += y[idx];
    const p = s / len;
    if (isClassification) {
      return 1 - p * p - (1 - p) * (1 - p);
    }
    let mse = 0;
    for (const idx of arrIdx) mse += (y[idx] - p) ** 2;
    return mse / len;
  };

  const parentImp = impurity(indices);
  if (parentImp <= 1e-9) {
    return { isLeaf: true, prediction: meanVal, samples: n };
  }

  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  // Optional feature subsampling for Random Forest
  const d = X[0]?.length ?? 1;
  const activeFeatures =
    featureCandidates.length < d
      ? [...featureCandidates]
          .sort(() => rng() - 0.5)
          .slice(0, Math.max(1, featureCandidates.length))
      : featureCandidates;

  for (const fIdx of activeFeatures) {
    const vals = indices.map((idx) => ({ val: X[idx][fIdx], idx })).sort((a, b) => a.val - b.val);
    const maxCandidates = Math.min(24, vals.length - 1);
    const step = Math.max(1, Math.floor((vals.length - 1) / maxCandidates));

    for (let i = step - 1; i < vals.length - 1; i += step) {
      if (Math.abs(vals[i].val - vals[i + 1].val) < 1e-9) continue;
      const thresh = (vals[i].val + vals[i + 1].val) / 2;
      const leftIdx: number[] = [];
      const rightIdx: number[] = [];
      for (const idx of indices) {
        if (X[idx][fIdx] <= thresh) leftIdx.push(idx);
        else rightIdx.push(idx);
      }
      if (leftIdx.length < minSamplesLeaf || rightIdx.length < minSamplesLeaf) continue;
      const weightedImp =
        (leftIdx.length / n) * impurity(leftIdx) + (rightIdx.length / n) * impurity(rightIdx);
      const gain = parentImp - weightedImp;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = thresh;
        bestLeft = leftIdx;
        bestRight = rightIdx;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-8) {
    return { isLeaf: true, prediction: meanVal, samples: n };
  }

  importances[bestFeature] += bestGain * n;

  return {
    isLeaf: false,
    prediction: meanVal,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    samples: n,
    left: buildCartTree(
      X,
      y,
      bestLeft,
      featureCandidates,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      isClassification,
      importances,
      rng
    ),
    right: buildCartTree(
      X,
      y,
      bestRight,
      featureCandidates,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      isClassification,
      importances,
      rng
    ),
  };
}

function queryTree(node: TreeNode, vec: number[]): { prediction: number; path: { featureIndex: number; op: string; threshold: number }[] } {
  const path: { featureIndex: number; op: string; threshold: number }[] = [];
  let cur = node;
  while (!cur.isLeaf && cur.featureIndex !== undefined && cur.threshold !== undefined) {
    if (vec[cur.featureIndex] <= cur.threshold) {
      path.push({ featureIndex: cur.featureIndex, op: '≤', threshold: cur.threshold });
      cur = cur.left ?? cur;
    } else {
      path.push({ featureIndex: cur.featureIndex, op: '>', threshold: cur.threshold });
      cur = cur.right ?? cur;
    }
  }
  return { prediction: cur.prediction, path };
}

function countTreeNodes(node: TreeNode): number {
  if (node.isLeaf) return 1;
  return 1 + (node.left ? countTreeNodes(node.left) : 0) + (node.right ? countTreeNodes(node.right) : 0);
}

function trainDecisionTree(
  trainX: number[][],
  trainY: number[],
  scaler: Scaler,
  params: HyperparameterValues,
  isClassification: boolean
): TrainedModel {
  const maxDepth = Math.max(1, Math.round(params.maxDepth ?? 4));
  const minSamplesLeaf = Math.max(1, Math.round(params.minSamplesLeaf ?? 3));
  const d = trainX[0]?.length ?? 1;
  const Xs = trainX.map((v) => transformVec(v, scaler));
  const importances = new Array(d).fill(0);
  const allIndices = Xs.map((_, i) => i);
  const allFeatures = Array.from({ length: d }, (_, j) => j);
  const rng = createSeededRng(17);

  const root = buildCartTree(
    Xs,
    trainY,
    allIndices,
    allFeatures,
    0,
    maxDepth,
    minSamplesLeaf,
    isClassification,
    importances,
    rng
  );

  const maxImp = Math.max(1e-8, ...importances);
  const normImp = importances.map((v) => v / maxImp);
  const nodeCount = countTreeNodes(root);

  return {
    predictProbOrValue: (rawVec) => queryTree(root, transformVec(rawVec, scaler)).prediction,
    featureImportance: normImp,
    lossHistory: [],
    summaryText: `CART 決策樹共建立 ${nodeCount} 個節點（最大深度 ${maxDepth}、葉節點下限 ${minSamplesLeaf} 筆），形成軸對齊矩形決策規則。`,
    explain: (rawVec, featureNames, featureLabels, classLabels) => {
      const xs = transformVec(rawVec, scaler);
      const { prediction, path } = queryTree(root, xs);
      const pathHits = new Array(featureNames.length).fill(0);
      const pathSteps = path.map((step, i) => {
        pathHits[step.featureIndex] += 1 / (i + 1);
        const fn = featureNames[step.featureIndex];
        const rawThresh = step.threshold * scaler.stds[step.featureIndex] + scaler.means[step.featureIndex];
        return `節點 ${i + 1}：${featureLabels[fn] ?? fn} ${step.op} ${rawThresh.toFixed(2)}`;
      });

      const contributions = featureNames.map((fn, j) => ({
        label: featureLabels[fn] ?? fn,
        value: Number(rawVec[j].toFixed(3)),
        impact: Number((pathHits[j] + normImp[j] * 0.25).toFixed(3)),
      }));

      if (isClassification) {
        const predClass = prediction >= 0.5 ? 1 : 0;
        const labelStr = classLabels ? classLabels[predClass] : `類別 ${predClass}`;
        return {
          predictedValue: predClass,
          probability: prediction,
          predictedLabel: labelStr,
          contributions: contributions.sort((a, b) => b.impact - a.impact),
          reasoningSteps: [
            ...(pathSteps.length > 0 ? pathSteps : ['樣本直接落於根節點區域']),
            `終端葉節點正類純度 = ${(prediction * 100).toFixed(1)}%，判定為「${labelStr}」`,
          ],
        };
      }

      return {
        predictedValue: prediction,
        contributions: contributions.sort((a, b) => b.impact - a.impact),
        reasoningSteps: [
          ...(pathSteps.length > 0 ? pathSteps : ['樣本直接落於根節點區域']),
          `終端葉節點樣本平均值 = ${prediction.toFixed(2)}`,
        ],
      };
    },
  };
}

// 4. Random Forest
function trainRandomForest(
  trainX: number[][],
  trainY: number[],
  scaler: Scaler,
  params: HyperparameterValues,
  isClassification: boolean
): TrainedModel {
  const nEstimators = Math.max(3, Math.round(params.nEstimators ?? 15));
  const maxDepth = Math.max(1, Math.round(params.maxDepth ?? 5));
  const subsampleRatio = Math.max(0.3, Math.min(1, params.subsampleRatio ?? 0.8));
  const d = trainX[0]?.length ?? 1;
  const Xs = trainX.map((v) => transformVec(v, scaler));
  const importances = new Array(d).fill(0);
  const rng = createSeededRng(2025);
  const trees: TreeNode[] = [];

  const nSub = Math.max(6, Math.round(Xs.length * subsampleRatio));
  const mTry = d <= 2 ? d : Math.max(2, Math.round(Math.sqrt(d)));

  for (let t = 0; t < nEstimators; t++) {
    const bagIndices: number[] = [];
    for (let i = 0; i < nSub; i++) {
      bagIndices.push(Math.floor(rng() * Xs.length));
    }
    const featIndices = Array.from({ length: d }, (_, j) => j)
      .sort(() => rng() - 0.5)
      .slice(0, mTry);

    const tree = buildCartTree(
      Xs,
      trainY,
      bagIndices,
      featIndices,
      0,
      maxDepth,
      2,
      isClassification,
      importances,
      rng
    );
    trees.push(tree);
  }

  const maxImp = Math.max(1e-8, ...importances);
  const normImp = importances.map((v) => v / maxImp);

  const predictProbOrValue = (rawVec: number[]) => {
    const xs = transformVec(rawVec, scaler);
    let sum = 0;
    for (const tree of trees) {
      sum += queryTree(tree, xs).prediction;
    }
    return sum / trees.length;
  };

  return {
    predictProbOrValue,
    featureImportance: normImp,
    lossHistory: [],
    summaryText: `隨機森林集結 ${nEstimators} 棵深度上限 ${maxDepth} 層的 Bootstrap 子樹，每次分裂隨機考察 ${mTry} 個特徵。`,
    explain: (rawVec, featureNames, featureLabels, classLabels) => {
      const xs = transformVec(rawVec, scaler);
      const treePreds = trees.map((t) => queryTree(t, xs).prediction);
      const avg = treePreds.reduce((a, b) => a + b, 0) / treePreds.length;

      const contributions = featureNames.map((fn, j) => ({
        label: featureLabels[fn] ?? fn,
        value: Number(rawVec[j].toFixed(3)),
        impact: Number(normImp[j].toFixed(3)),
      }));

      if (isClassification) {
        const votes1 = treePreds.filter((p) => p >= 0.5).length;
        const votes0 = treePreds.length - votes1;
        const predClass = avg >= 0.5 ? 1 : 0;
        const labelStr = classLabels ? classLabels[predClass] : `類別 ${predClass}`;
        return {
          predictedValue: predClass,
          probability: avg,
          predictedLabel: labelStr,
          contributions: contributions.sort((a, b) => b.impact - a.impact),
          reasoningSteps: [
            `${nEstimators} 棵決策樹共同投票：${votes1} 棵傾向正類、${votes0} 棵傾向負類`,
            `集成平均機率 = ${(avg * 100).toFixed(1)}%，判定為「${labelStr}」`,
          ],
        };
      }

      const stdPred = Math.sqrt(
        treePreds.reduce((s, v) => s + (v - avg) ** 2, 0) / treePreds.length
      );
      return {
        predictedValue: avg,
        contributions: contributions.sort((a, b) => b.impact - a.impact),
        reasoningSteps: [
          `${nEstimators} 棵迴歸樹預測平均值 = ${avg.toFixed(2)}（樹間標準差 ±${stdPred.toFixed(2)}）`,
          `多樹平均有效抵消單棵決策樹的局部雜訊震盪`,
        ],
      };
    },
  };
}

// 5. RBF Kernel SVM (Dual Coordinate / Kernel Pegasos Approximation)
function trainRbfSvm(
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  scaler: Scaler,
  params: HyperparameterValues
): TrainedModel {
  const n = trainX.length;
  const d = trainX[0]?.length ?? 1;
  const gamma = Math.max(0.05, params.gamma ?? 1.8);
  const cReg = Math.max(0.1, params.cReg ?? 2.0);
  const Xs = trainX.map((v) => transformVec(v, scaler));
  const XtestS = testX.map((v) => transformVec(v, scaler));
  const ySigned = trainY.map((v) => (v >= 0.5 ? 1 : -1));

  // Precompute Gram Matrix K(i, j)
  const K: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    K[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      let distSq = 0;
      for (let f = 0; f < d; f++) {
        const diff = Xs[i][f] - Xs[j][f];
        distSq += diff * diff;
      }
      const kval = Math.exp(-gamma * distSq);
      K[i][j] = kval;
      K[j][i] = kval;
    }
  }

  // Dual coordinate descent for L1-Hinge SVM
  const alpha = new Array(n).fill(0);
  let bias = 0;
  const maxIter = 40;
  const lossHistory: LossHistoryPoint[] = [];

  const marginAt = (vec: number[]) => {
    let score = bias;
    for (let i = 0; i < n; i++) {
      if (alpha[i] === 0) continue;
      let distSq = 0;
      for (let f = 0; f < d; f++) {
        const diff = Xs[i][f] - vec[f];
        distSq += diff * diff;
      }
      score += alpha[i] * ySigned[i] * Math.exp(-gamma * distSq);
    }
    return score;
  };

  for (let iter = 1; iter <= maxIter; iter++) {
    for (let i = 0; i < n; i++) {
      let wx = bias;
      for (let j = 0; j < n; j++) {
        if (alpha[j] !== 0) wx += alpha[j] * ySigned[j] * K[i][j];
      }
      const grad = 1 - ySigned[i] * wx;
      const step = grad / Math.max(1e-6, K[i][i]);
      const oldA = alpha[i];
      alpha[i] = Math.max(0, Math.min(cReg, alpha[i] + step * 0.45));
      const deltaA = alpha[i] - oldA;
      if (deltaA !== 0) {
        bias += 0.12 * deltaA * ySigned[i];
      }
    }

    if (iter === 1 || iter % 4 === 0 || iter === maxIter) {
      let trHinge = 0;
      for (let i = 0; i < n; i++) {
        let wx = bias;
        for (let j = 0; j < n; j++) {
          if (alpha[j] !== 0) wx += alpha[j] * ySigned[j] * K[i][j];
        }
        trHinge += Math.max(0, 1 - ySigned[i] * wx);
      }
      let teHinge = 0;
      for (let i = 0; i < XtestS.length; i++) {
        const yt = testY[i] >= 0.5 ? 1 : -1;
        teHinge += Math.max(0, 1 - yt * marginAt(XtestS[i]));
      }
      lossHistory.push({
        step: iter,
        trainLoss: Number((trHinge / Math.max(1, n)).toFixed(4)),
        testLoss: Number((teHinge / Math.max(1, XtestS.length)).toFixed(4)),
      });
    }
  }

  const svCount = alpha.filter((a) => a > 1e-4).length;

  // Feature sensitivity via average gradient norm across training samples
  const featSens = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    if (alpha[i] <= 1e-4) continue;
    for (let f = 0; f < d; f++) {
      featSens[f] += Math.abs(alpha[i] * Xs[i][f]);
    }
  }
  const maxSens = Math.max(1e-8, ...featSens);

  return {
    predictProbOrValue: (rawVec) => sigmoid(marginAt(transformVec(rawVec, scaler)) * 2.2),
    featureImportance: featSens.map((v) => v / maxSens),
    lossHistory,
    summaryText: `RBF 核支持向量機篩選出 ${svCount} 筆關鍵支持向量（總樣本 ${n} 筆），核寬度 γ=${gamma.toFixed(1)}，懲罰係數 C=${cReg.toFixed(1)}。`,
    explain: (rawVec, featureNames, featureLabels, classLabels) => {
      const xs = transformVec(rawVec, scaler);
      let score = bias;
      const svImpacts: { idx: number; contribution: number; label: number; dist: number }[] = [];

      for (let i = 0; i < n; i++) {
        if (alpha[i] <= 1e-4) continue;
        let distSq = 0;
        for (let f = 0; f < d; f++) {
          const diff = Xs[i][f] - xs[f];
          distSq += diff * diff;
        }
        const kVal = Math.exp(-gamma * distSq);
        const contrib = alpha[i] * ySigned[i] * kVal;
        score += contrib;
        svImpacts.push({ idx: i, contribution: contrib, label: trainY[i], dist: Math.sqrt(distSq) });
      }

      svImpacts.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
      const prob = sigmoid(score * 2.2);
      const predClass = prob >= 0.5 ? 1 : 0;
      const labelStr = classLabels ? classLabels[predClass] : `類別 ${predClass}`;

      const topSv = svImpacts[0];
      const contributions = featureNames.map((fn, j) => ({
        label: featureLabels[fn] ?? fn,
        value: Number(rawVec[j].toFixed(3)),
        impact: topSv
          ? Number((Math.exp(-gamma * (xs[j] - Xs[topSv.idx][j]) ** 2) * ySigned[topSv.idx]).toFixed(3))
          : 0,
      }));

      return {
        predictedValue: predClass,
        probability: prob,
        predictedLabel: labelStr,
        contributions,
        reasoningSteps: [
          `共 ${svCount} 個支持向量透過高斯核函數計算邊界分數 f(x) = ${score.toFixed(3)}`,
          topSv
            ? `主導推論支持向量 #${topSv.idx + 1}（距離 ${topSv.dist.toFixed(2)}）貢獻拉力 ${topSv.contribution >= 0 ? '+' : ''}${topSv.contribution.toFixed(3)}`
            : '無顯著鄰近支持向量',
          `經邊距機率校準 P(y=1) = ${(prob * 100).toFixed(1)}%，判定為「${labelStr}」`,
        ],
      };
    },
  };
}

// 6. Polynomial Ridge Regression
function trainPolyRidge(
  trainX: number[][],
  trainY: number[],
  scaler: Scaler,
  params: HyperparameterValues,
  activeXIdx: number
): TrainedModel {
  const degree = Math.max(1, Math.min(10, Math.round(params.degree ?? 3)));
  const alpha = Math.max(0, params.alpha ?? 0.1);
  const d = trainX[0]?.length ?? 1;

  // Build design row: [1, (all standardized features), x_active^2, ..., x_active^degree]
  const buildPhi = (rawVec: number[]) => {
    const xs = transformVec(rawVec, scaler);
    const phi: number[] = [1];
    for (let j = 0; j < d; j++) phi.push(xs[j]);
    const xMain = xs[activeXIdx] ?? xs[0] ?? 0;
    for (let p = 2; p <= degree; p++) {
      phi.push(Math.pow(xMain, p));
    }
    return phi;
  };

  const Phi = trainX.map(buildPhi);
  const m = Phi[0]?.length ?? 1;

  // Normal equation: (Phi^T Phi + alpha * Reg) w = Phi^T y
  const A: number[][] = Array.from({ length: m }, () => new Array(m).fill(0));
  const b = new Array(m).fill(0);

  for (let i = 0; i < Phi.length; i++) {
    const row = Phi[i];
    const yi = trainY[i];
    for (let r = 0; r < m; r++) {
      b[r] += row[r] * yi;
      for (let c = 0; c < m; c++) {
        A[r][c] += row[r] * row[c];
      }
    }
  }

  // Do not penalize bias term A[0][0]
  for (let k = 1; k < m; k++) {
    A[k][k] += alpha + 1e-6;
  }
  A[0][0] += 1e-8;

  const weights = solveLinearSystem(A, b);

  const predictValue = (rawVec: number[]) => {
    const phi = buildPhi(rawVec);
    let pred = 0;
    for (let k = 0; k < m; k++) pred += weights[k] * phi[k];
    return pred;
  };

  const featMag = new Array(d).fill(0);
  for (let j = 0; j < d; j++) {
    featMag[j] = Math.abs(weights[1 + j] ?? 0);
  }
  // Attribute higher-order terms on activeXIdx to that feature
  for (let k = 1 + d; k < m; k++) {
    featMag[activeXIdx] += Math.abs(weights[k] ?? 0);
  }
  const maxMag = Math.max(1e-8, ...featMag);

  return {
    predictProbOrValue: predictValue,
    featureImportance: featMag.map((v) => v / maxMag),
    lossHistory: [],
    summaryText: `${degree} 階多項式嶺迴歸（L2 α=${alpha.toFixed(2)}），透過閉式正規方程解出 ${m} 項係數（含截距 w₀=${weights[0].toFixed(1)}）。`,
    explain: (rawVec, featureNames, featureLabels) => {
      const phi = buildPhi(rawVec);
      const pred = predictValue(rawVec);
      const contributions = featureNames.map((fn, j) => {
        let impact = (weights[1 + j] ?? 0) * phi[1 + j];
        if (j === activeXIdx) {
          for (let k = 1 + d; k < m; k++) {
            impact += (weights[k] ?? 0) * phi[k];
          }
        }
        return {
          label: featureLabels[fn] ?? fn,
          value: Number(rawVec[j].toFixed(3)),
          impact: Number(impact.toFixed(2)),
        };
      });

      return {
        predictedValue: pred,
        contributions: contributions.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact)),
        reasoningSteps: [
          `基準截距 w₀ = ${weights[0].toFixed(2)}，主要特徵展開至 ${degree} 次多項式`,
          `高階項經 L2 正則化 (α=${alpha.toFixed(2)}) 抑制係數震盪`,
          `加總所有多項式項目後，預測目標值 = ${pred.toFixed(2)}`,
        ],
      };
    },
  };
}

function trainSingleModel(
  modelId: ModelId,
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  scaler: Scaler,
  params: HyperparameterValues,
  isClassification: boolean,
  activeXIdx: number
): TrainedModel {
  switch (modelId) {
    case 'logistic':
      return trainLogisticRegression(trainX, trainY, testX, testY, scaler, params);
    case 'knn':
      return trainKNN(trainX, trainY, scaler, params, isClassification);
    case 'decision_tree':
      return trainDecisionTree(trainX, trainY, scaler, params, isClassification);
    case 'random_forest':
      return trainRandomForest(trainX, trainY, scaler, params, isClassification);
    case 'rbf_svm':
      return trainRbfSvm(trainX, trainY, testX, testY, scaler, params);
    case 'poly_ridge':
    default:
      return trainPolyRidge(trainX, trainY, scaler, params, activeXIdx);
  }
}

function computeAccuracy(preds: number[], truths: number[]): number {
  if (preds.length === 0) return 0;
  let correct = 0;
  for (let i = 0; i < preds.length; i++) {
    const p = preds[i] >= 0.5 ? 1 : 0;
    const t = truths[i] >= 0.5 ? 1 : 0;
    if (p === t) correct++;
  }
  return correct / preds.length;
}

function computeR2(preds: number[], truths: number[]): number {
  if (preds.length === 0) return 0;
  const mean = truths.reduce((a, b) => a + b, 0) / truths.length;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < truths.length; i++) {
    ssRes += (truths[i] - preds[i]) ** 2;
    ssTot += (truths[i] - mean) ** 2;
  }
  if (ssTot < 1e-10) return 1;
  return 1 - ssRes / ssTot;
}

function computeRocAndAuc(probs: number[], truths: number[]): { rocCurve: ROCPoint[]; auc: number } {
  const thresholds = Array.from({ length: 25 }, (_, i) => i / 24).reverse();
  const totalPos = truths.filter((t) => t >= 0.5).length || 1;
  const totalNeg = truths.filter((t) => t < 0.5).length || 1;

  const rocCurve: ROCPoint[] = thresholds.map((th) => {
    let tp = 0;
    let fp = 0;
    for (let i = 0; i < probs.length; i++) {
      const predPos = probs[i] >= th;
      const truePos = truths[i] >= 0.5;
      if (predPos && truePos) tp++;
      if (predPos && !truePos) fp++;
    }
    return {
      fpr: Number((fp / totalNeg).toFixed(4)),
      tpr: Number((tp / totalPos).toFixed(4)),
      threshold: Number(th.toFixed(2)),
    };
  });

  // Sort by FPR ascending for trapezoidal AUC
  const sorted = [...rocCurve].sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
  let auc = 0;
  for (let i = 1; i < sorted.length; i++) {
    const dx = sorted[i].fpr - sorted[i - 1].fpr;
    const avgY = (sorted[i].tpr + sorted[i - 1].tpr) / 2;
    auc += dx * avgY;
  }
  return { rocCurve, auc: Number(Math.max(0, Math.min(1, auc)).toFixed(4)) };
}

export function trainAndEvaluate(options: {
  dataset: Dataset;
  modelId: ModelId;
  params: HyperparameterValues;
  trainRatio: number;
  standardized: boolean;
  xFeature: string;
  yFeature: string;
  splitSeed?: number;
}): TrainingResult {
  const {
    dataset,
    modelId,
    params,
    trainRatio,
    standardized,
    xFeature,
    yFeature,
    splitSeed = 42,
  } = options;

  const isClassification = dataset.task === 'classification';
  const featureNames = dataset.featureNames;
  const xIdx = Math.max(0, featureNames.indexOf(xFeature));
  const yIdx = Math.max(0, featureNames.indexOf(yFeature));

  // Deterministic shuffle for train/test split
  const rng = createSeededRng(splitSeed);
  const shuffled = [...dataset.points]
    .map((pt) => ({ pt, r: rng() }))
    .sort((a, b) => a.r - b.r)
    .map((x) => x.pt);

  const splitIdx = Math.max(
    4,
    Math.min(shuffled.length - 2, Math.round(shuffled.length * trainRatio))
  );
  const trainPts = shuffled.slice(0, splitIdx);
  const testPts = shuffled.slice(splitIdx);

  const toVec = (pt: DataPoint) => featureNames.map((fn) => pt.features[fn] ?? 0);
  const trainX = trainPts.map(toVec);
  const trainY = trainPts.map((pt) => pt.target);
  const testX = testPts.map(toVec);
  const testY = testPts.map((pt) => pt.target);

  const scaler = fitScaler(trainX, standardized);
  const trained = trainSingleModel(
    modelId,
    trainX,
    trainY,
    testX,
    testY,
    scaler,
    params,
    isClassification,
    xIdx
  );

  const trainPreds = trainX.map((v) => trained.predictProbOrValue(v));
  const testPreds = testX.map((v) => trained.predictProbOrValue(v));

  const pointEvaluations: PointEvaluation[] = [
    ...trainPts.map((pt, i) => {
      const pred = trainPreds[i];
      return {
        point: pt,
        split: 'train' as const,
        predicted: isClassification ? (pred >= 0.5 ? 1 : 0) : pred,
        probability: isClassification ? pred : undefined,
        residual: isClassification ? undefined : pt.target - pred,
        correct: isClassification ? (pred >= 0.5 ? 1 : 0) === (pt.target >= 0.5 ? 1 : 0) : undefined,
      };
    }),
    ...testPts.map((pt, i) => {
      const pred = testPreds[i];
      return {
        point: pt,
        split: 'test' as const,
        predicted: isClassification ? (pred >= 0.5 ? 1 : 0) : pred,
        probability: isClassification ? pred : undefined,
        residual: isClassification ? undefined : pt.target - pred,
        correct: isClassification ? (pred >= 0.5 ? 1 : 0) === (pt.target >= 0.5 ? 1 : 0) : undefined,
      };
    }),
  ];

  // Feature importance list
  const featureImportance: FeatureImportanceItem[] = featureNames
    .map((fn, j) => ({
      feature: fn,
      label: dataset.featureLabels[fn] ?? fn,
      importance: Number((trained.featureImportance[j] ?? 0).toFixed(3)),
    }))
    .sort((a, b) => b.importance - a.importance);

  // Baseline mean feature vector for 2D slice / 1D regression curve
  const meanRawVec = featureNames.map((fn) => {
    let sum = 0;
    for (const p of dataset.points) sum += p.features[fn] ?? 0;
    return sum / Math.max(1, dataset.points.length);
  });

  // Bounds for active visualization axes
  const xVals = dataset.points.map((p) => p.features[xFeature] ?? 0);
  const yVals = isClassification
    ? dataset.points.map((p) => p.features[yFeature] ?? 0)
    : dataset.points.map((p) => p.target);

  const rawXMin = Math.min(...xVals);
  const rawXMax = Math.max(...xVals);
  const xPad = Math.max(0.25, (rawXMax - rawXMin) * 0.1);
  const xMin = rawXMin - xPad;
  const xMax = rawXMax + xPad;

  const rawYMin = Math.min(...yVals);
  const rawYMax = Math.max(...yVals);
  const yPad = Math.max(0.25, (rawYMax - rawYMin) * 0.12);
  const yMin = rawYMin - yPad;
  const yMax = rawYMax + yPad;

  let decisionGrid: DecisionGrid | undefined;
  let regressionCurve: RegressionCurvePoint[] | undefined;

  if (isClassification) {
    const resolution = 48;
    const values: number[] = new Array(resolution * resolution);
    for (let row = 0; row < resolution; row++) {
      // row 0 = top (yMax) down to yMin
      const yVal = yMax - (row / (resolution - 1)) * (yMax - yMin);
      for (let col = 0; col < resolution; col++) {
        const xVal = xMin + (col / (resolution - 1)) * (xMax - xMin);
        const probe = [...meanRawVec];
        probe[xIdx] = xVal;
        probe[yIdx] = yVal;
        values[row * resolution + col] = trained.predictProbOrValue(probe);
      }
    }
    decisionGrid = { resolution, xMin, xMax, yMin, yMax, values };
  } else {
    const steps = 80;
    regressionCurve = Array.from({ length: steps }, (_, i) => {
      const xVal = xMin + (i / (steps - 1)) * (xMax - xMin);
      const probe = [...meanRawVec];
      probe[xIdx] = xVal;
      return {
        x: xVal,
        yPred: trained.predictProbOrValue(probe),
      };
    });
  }

  // Complexity Tradeoff Curve (Sweep the key complexity hyperparameter)
  const complexityCurve = computeComplexitySweep(
    modelId,
    trainX,
    trainY,
    testX,
    testY,
    scaler,
    params,
    isClassification,
    xIdx
  );

  const predictPoint = (features: Record<string, number>) => {
    const vec = featureNames.map((fn, j) => features[fn] ?? meanRawVec[j] ?? 0);
    return trained.explain(vec, featureNames, dataset.featureLabels, dataset.classLabels);
  };

  if (isClassification) {
    const trainAccuracy = Number(computeAccuracy(trainPreds, trainY).toFixed(4));
    const testAccuracy = Number(computeAccuracy(testPreds, testY).toFixed(4));
    let tp = 0;
    let fp = 0;
    let fn = 0;
    let tn = 0;
    for (let i = 0; i < testPreds.length; i++) {
      const p = testPreds[i] >= 0.5 ? 1 : 0;
      const t = testY[i] >= 0.5 ? 1 : 0;
      if (p === 1 && t === 1) tp++;
      else if (p === 1 && t === 0) fp++;
      else if (p === 0 && t === 1) fn++;
      else tn++;
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const confusionMatrix: ConfusionMatrix = { tp, fp, fn, tn };
    const { rocCurve, auc } = computeRocAndAuc(testPreds, testY);

    return {
      task: 'classification',
      modelId,
      trainRatio,
      standardized,
      xFeature,
      yFeature,
      trainCount: trainPts.length,
      testCount: testPts.length,
      trainAccuracy,
      testAccuracy,
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1Score: Number(f1Score.toFixed(4)),
      rocAuc: auc,
      confusionMatrix,
      rocCurve,
      decisionGrid,
      lossHistory: trained.lossHistory,
      complexityCurve,
      featureImportance,
      pointEvaluations,
      modelSummaryText: trained.summaryText,
      predictPoint,
    };
  }

  // Regression metrics
  const trainR2 = Number(computeR2(trainPreds, trainY).toFixed(4));
  const testR2 = Number(computeR2(testPreds, testY).toFixed(4));
  let mse = 0;
  let mae = 0;
  for (let i = 0; i < testPreds.length; i++) {
    const err = testY[i] - testPreds[i];
    mse += err * err;
    mae += Math.abs(err);
  }
  mse /= Math.max(1, testPreds.length);
  mae /= Math.max(1, testPreds.length);
  const rmse = Math.sqrt(mse);

  return {
    task: 'regression',
    modelId,
    trainRatio,
    standardized,
    xFeature,
    yFeature,
    trainCount: trainPts.length,
    testCount: testPts.length,
    trainR2,
    testR2,
    mse: Number(mse.toFixed(3)),
    rmse: Number(rmse.toFixed(3)),
    mae: Number(mae.toFixed(3)),
    regressionCurve,
    lossHistory: trained.lossHistory,
    complexityCurve,
    featureImportance,
    pointEvaluations,
    modelSummaryText: trained.summaryText,
    predictPoint,
  };
}

function computeComplexitySweep(
  modelId: ModelId,
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  scaler: Scaler,
  baseParams: HyperparameterValues,
  isClassification: boolean,
  activeXIdx: number
): ComplexityCurvePoint[] {
  const sweepValues: { label: string; key: string; val: number }[] = (() => {
    switch (modelId) {
      case 'knn':
        return [1, 2, 3, 5, 8, 12, 18, 25].map((v) => ({ label: `K=${v}`, key: 'k', val: v }));
      case 'decision_tree':
        return [1, 2, 3, 4, 5, 6, 8, 10].map((v) => ({ label: `深度 ${v}`, key: 'maxDepth', val: v }));
      case 'random_forest':
        return [3, 5, 9, 15, 23, 31, 41].map((v) => ({ label: `${v}棵樹`, key: 'nEstimators', val: v }));
      case 'rbf_svm':
        return [0.2, 0.5, 1.0, 1.8, 3.0, 5.0, 8.0].map((v) => ({ label: `γ=${v}`, key: 'gamma', val: v }));
      case 'logistic':
        return [0.05, 0.2, 0.5, 1.5, 3.0, 6.0, 10.0].map((v) => ({ label: `C=${v}`, key: 'cReg', val: v }));
      case 'poly_ridge':
      default:
        return [1, 2, 3, 4, 5, 6, 8, 10].map((v) => ({ label: `${v}階`, key: 'degree', val: v }));
    }
  })();

  return sweepValues.map((item) => {
    const modParams = { ...baseParams, [item.key]: item.val };
    const m = trainSingleModel(
      modelId,
      trainX,
      trainY,
      testX,
      testY,
      scaler,
      modParams,
      isClassification,
      activeXIdx
    );
    const trPred = trainX.map((v) => m.predictProbOrValue(v));
    const tePred = testX.map((v) => m.predictProbOrValue(v));
    const trainScore = isClassification
      ? computeAccuracy(trPred, trainY)
      : Math.max(-1, computeR2(trPred, trainY));
    const testScore = isClassification
      ? computeAccuracy(tePred, testY)
      : Math.max(-1, computeR2(tePred, testY));

    return {
      paramLabel: item.label,
      paramValue: item.val,
      trainScore: Number(trainScore.toFixed(4)),
      testScore: Number(testScore.toFixed(4)),
    };
  });
}
