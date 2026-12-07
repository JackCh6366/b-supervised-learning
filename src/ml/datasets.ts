import type { DataPoint, Dataset, DatasetStats } from './types';

// Deterministic PRNG for reproducible synthetic datasets and train/test splits
export function createSeededRng(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export function generateMoonsPoints(noise = 0.16, count = 160, seed = 42): DataPoint[] {
  const rng = createSeededRng(seed);
  const half = Math.floor(count / 2);
  const points: DataPoint[] = [];

  for (let i = 0; i < half; i++) {
    const angle = (Math.PI * i) / half;
    const x1 = Math.cos(angle) + gaussianNoise(rng) * noise;
    const x2 = Math.sin(angle) + gaussianNoise(rng) * noise;
    points.push({
      id: `moons-0-${i}`,
      features: { x1: Number(x1.toFixed(3)), x2: Number(x2.toFixed(3)) },
      target: 0,
    });
  }

  for (let i = 0; i < count - half; i++) {
    const angle = (Math.PI * i) / (count - half);
    const x1 = 1 - Math.cos(angle) + gaussianNoise(rng) * noise;
    const x2 = 1 - Math.sin(angle) - 0.5 + gaussianNoise(rng) * noise;
    points.push({
      id: `moons-1-${i}`,
      features: { x1: Number(x1.toFixed(3)), x2: Number(x2.toFixed(3)) },
      target: 1,
    });
  }

  return points;
}

export function generateCirclesPoints(noise = 0.1, count = 160, seed = 108): DataPoint[] {
  const rng = createSeededRng(seed);
  const half = Math.floor(count / 2);
  const points: DataPoint[] = [];

  for (let i = 0; i < half; i++) {
    const angle = rng() * 2 * Math.PI;
    const r = 1.0 + gaussianNoise(rng) * noise;
    points.push({
      id: `circles-0-${i}`,
      features: {
        x1: Number((r * Math.cos(angle)).toFixed(3)),
        x2: Number((r * Math.sin(angle)).toFixed(3)),
      },
      target: 0,
    });
  }

  for (let i = 0; i < count - half; i++) {
    const angle = rng() * 2 * Math.PI;
    const r = 0.42 + gaussianNoise(rng) * noise;
    points.push({
      id: `circles-1-${i}`,
      features: {
        x1: Number((r * Math.cos(angle)).toFixed(3)),
        x2: Number((r * Math.sin(angle)).toFixed(3)),
      },
      target: 1,
    });
  }

  return points;
}

export function generateChurnPoints(noise = 0.14, count = 150, seed = 777): DataPoint[] {
  const rng = createSeededRng(seed);
  const points: DataPoint[] = [];

  for (let i = 0; i < count; i++) {
    const usageHours = Number((4 + rng() * 46).toFixed(1)); // Monthly usage hours (4..50)
    const supportTickets = Math.round(rng() * 8); // Support tickets (0..8)
    const tenureMonths = Math.round(1 + rng() * 35); // Months as customer
    const monthlySpend = Number((390 + rng() * 1600).toFixed(0)); // NTD

    // True underlying churn logit
    const logit =
      -0.095 * (usageHours - 24) +
      0.58 * (supportTickets - 2.6) -
      0.045 * (tenureMonths - 14) +
      0.0008 * (monthlySpend - 1100) +
      gaussianNoise(rng) * noise * 4.2;

    const prob = 1 / (1 + Math.exp(-logit));
    const target = prob >= 0.5 ? 1 : 0;

    points.push({
      id: `churn-${i}`,
      features: {
        usageHours,
        supportTickets,
        tenureMonths,
        monthlySpend,
      },
      target,
    });
  }

  return points;
}

export function generateHousingPoints(noise = 0.15, count = 110, seed = 314): DataPoint[] {
  const rng = createSeededRng(seed);
  const points: DataPoint[] = [];

  for (let i = 0; i < count; i++) {
    const areaPing = Number((12 + rng() * 58).toFixed(1)); // 12..70 坪
    const buildingAge = Number((1 + rng() * 40).toFixed(1)); // 1..41 年
    const mrtMinutes = Number((2 + rng() * 22).toFixed(1)); // 2..24 分鐘

    // Non-linear diminishing returns + age/distance penalty
    const basePrice =
      420 +
      46 * areaPing -
      0.21 * areaPing * areaPing -
      11.5 * buildingAge -
      18 * mrtMinutes +
      gaussianNoise(rng) * noise * 420;

    const price = Number(Math.max(480, basePrice).toFixed(1));

    points.push({
      id: `housing-${i}`,
      features: {
        areaPing,
        buildingAge,
        mrtMinutes,
      },
      target: price,
    });
  }

  return points;
}

export function generateSinusoidalPoints(noise = 0.22, count = 90, seed = 2026): DataPoint[] {
  const rng = createSeededRng(seed);
  const points: DataPoint[] = [];

  for (let i = 0; i < count; i++) {
    const tempRatio = Number((-1.0 + (2.0 * i) / (count - 1) + (rng() - 0.5) * 0.06).toFixed(3));
    const yieldScore = Number(
      (
        65 +
        22 * Math.sin(Math.PI * tempRatio * 1.15) +
        7 * Math.cos(2.2 * Math.PI * tempRatio) +
        gaussianNoise(rng) * noise * 18
      ).toFixed(2)
    );

    points.push({
      id: `sine-${i}`,
      features: {
        tempRatio,
        pressureIndex: Number((1.0 + 0.35 * tempRatio + gaussianNoise(rng) * 0.12).toFixed(3)),
      },
      target: yieldScore,
    });
  }

  return points;
}

export function buildPresetDataset(id: string, noise = 0.15): Dataset {
  switch (id) {
    case 'circles':
      return {
        id: 'circles',
        name: '同心圓非線性邊界',
        subtitle: '非線性環狀分佈 · 二元分類',
        task: 'classification',
        description:
          '內圈與外圈樣本在原始二維平面無法用單一直線切割，適合觀察線性模型的限制與 RBF 核、KNN 及決策樹如何建立封閉邊界。',
        featureNames: ['x1', 'x2'],
        featureLabels: { x1: '特徵 X₁ (水平座標)', x2: '特徵 X₂ (垂直座標)' },
        targetLabel: '分類類別',
        classLabels: ['外環樣本 (0)', '核心樣本 (1)'],
        defaultXFeature: 'x1',
        defaultYFeature: 'x2',
        isSynthetic: true,
        points: generateCirclesPoints(noise),
      };
    case 'churn':
      return {
        id: 'churn',
        name: '訂閱顧客流失預測',
        subtitle: '四維商業特徵 · 實務分類',
        task: 'classification',
        description:
          '模擬 SaaS 訂閱平台的顧客行為數據（月使用時數、客服回報次數、累積月數、月費金額），可用於練習標準化與權重特徵歸因。',
        featureNames: ['usageHours', 'supportTickets', 'tenureMonths', 'monthlySpend'],
        featureLabels: {
          usageHours: '月均使用時數 (hr)',
          supportTickets: '近季客訴次數 (次)',
          tenureMonths: '已訂閱月數 (月)',
          monthlySpend: '月費方案 (NTD)',
        },
        targetLabel: '流失狀態',
        classLabels: ['穩定留存 (0)', '高流失風險 (1)'],
        defaultXFeature: 'usageHours',
        defaultYFeature: 'supportTickets',
        isSynthetic: true,
        points: generateChurnPoints(noise),
      };
    case 'housing':
      return {
        id: 'housing',
        name: '都會區住宅估價分析',
        subtitle: '三維實務數據 · 連續迴歸',
        task: 'regression',
        description:
          '探索房屋坪數、屋齡與通勤距離對成交總價（萬元）的非線性影響，並透過殘差圖檢驗過擬合與正則化效果。',
        featureNames: ['areaPing', 'buildingAge', 'mrtMinutes'],
        featureLabels: {
          areaPing: '建物坪數 (坪)',
          buildingAge: '屋齡 (年)',
          mrtMinutes: '距捷運步行 (分)',
        },
        targetLabel: '預估總價 (萬元)',
        defaultXFeature: 'areaPing',
        defaultYFeature: 'areaPing',
        isSynthetic: true,
        points: generateHousingPoints(noise),
      };
    case 'sinusoidal':
      return {
        id: 'sinusoidal',
        name: '製程溫控與良率曲線',
        subtitle: '偏差與變異權衡 · 非線性迴歸',
        task: 'regression',
        description:
          '經典的波形反應曲線，用於直觀實驗多項式階數或決策樹深度過低（欠擬合）與過高（過擬合雜訊）的現象。',
        featureNames: ['tempRatio', 'pressureIndex'],
        featureLabels: {
          tempRatio: '標準化溫差係數',
          pressureIndex: '腔體壓力指標',
        },
        targetLabel: '製程良率 (%)',
        defaultXFeature: 'tempRatio',
        defaultYFeature: 'tempRatio',
        isSynthetic: true,
        points: generateSinusoidalPoints(noise),
      };
    case 'moons':
    default:
      return {
        id: 'moons',
        name: '雙月交錯分佈數據',
        subtitle: '彎月非線性邊界 · 二元分類',
        task: 'classification',
        description:
          '兩組呈交錯弦月形狀的二維樣本群，是檢驗分類器捕捉局部曲率與邊界平滑度最經典的基準實驗場。',
        featureNames: ['x1', 'x2'],
        featureLabels: { x1: '特徵 X₁', x2: '特徵 X₂' },
        targetLabel: '分類類別',
        classLabels: ['類別 A (0)', '類別 B (1)'],
        defaultXFeature: 'x1',
        defaultYFeature: 'x2',
        isSynthetic: true,
        points: generateMoonsPoints(noise),
      };
  }
}

export const PRESET_DATASET_IDS = ['moons', 'circles', 'churn', 'housing', 'sinusoidal'] as const;

export function computeDatasetStats(dataset: Dataset): DatasetStats {
  const count = dataset.points.length;
  const featureMeans: Record<string, number> = {};
  const featureStds: Record<string, number> = {};
  const featureMins: Record<string, number> = {};
  const featureMaxs: Record<string, number> = {};
  const featureCorrelations: Record<string, number> = {};

  if (count === 0) {
    return {
      count: 0,
      featureMeans,
      featureStds,
      featureMins,
      featureMaxs,
      featureCorrelations,
      targetMin: 0,
      targetMax: 0,
      targetMean: 0,
    };
  }

  let targetSum = 0;
  let targetMin = Infinity;
  let targetMax = -Infinity;
  let class0 = 0;
  let class1 = 0;

  for (const p of dataset.points) {
    targetSum += p.target;
    if (p.target < targetMin) targetMin = p.target;
    if (p.target > targetMax) targetMax = p.target;
    if (p.target >= 0.5) class1++;
    else class0++;
  }
  const targetMean = targetSum / count;

  let targetVar = 0;
  for (const p of dataset.points) {
    targetVar += (p.target - targetMean) ** 2;
  }
  const targetStd = Math.sqrt(targetVar / count) || 1e-8;

  for (const fname of dataset.featureNames) {
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (const p of dataset.points) {
      const v = p.features[fname] ?? 0;
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const mean = sum / count;
    let variance = 0;
    let cov = 0;
    for (const p of dataset.points) {
      const v = p.features[fname] ?? 0;
      variance += (v - mean) ** 2;
      cov += (v - mean) * (p.target - targetMean);
    }
    const std = Math.sqrt(variance / count) || 1e-8;
    const corr = cov / (count * std * targetStd);

    featureMeans[fname] = Number(mean.toFixed(4));
    featureStds[fname] = Number(std.toFixed(4));
    featureMins[fname] = Number(min.toFixed(4));
    featureMaxs[fname] = Number(max.toFixed(4));
    featureCorrelations[fname] = Number(Math.max(-1, Math.min(1, corr)).toFixed(4));
  }

  return {
    count,
    featureMeans,
    featureStds,
    featureMins,
    featureMaxs,
    featureCorrelations,
    targetMin: Number(targetMin.toFixed(4)),
    targetMax: Number(targetMax.toFixed(4)),
    targetMean: Number(targetMean.toFixed(4)),
    classBalance: dataset.task === 'classification' ? { class0, class1 } : undefined,
  };
}

export function parseCsvToDataset(
  csvText: string,
  fileName: string
): { dataset?: Dataset; error?: string } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 12) {
    return { error: 'CSV 至少需要標題列與 11 筆以上的數值樣本列。' };
  }

  const headers = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  if (headers.length < 2) {
    return { error: 'CSV 至少需要 1 個數值特徵欄位與 1 個目標欄位（最後一欄預設為目標）。' };
  }

  const rawRows: number[][] = [];
  for (let i = 1; i < Math.min(lines.length, 601); i++) {
    const cols = lines[i].split(',').map((c) => c.trim().replace(/^"|"$/g, ''));
    if (cols.length !== headers.length) continue;
    const nums = cols.map((v) => Number(v));
    if (nums.some((n) => !Number.isFinite(n))) continue;
    rawRows.push(nums);
  }

  if (rawRows.length < 10) {
    return { error: '有效的純數值資料列不足 10 筆，請確認欄位皆為數字且無缺失文字。' };
  }

  const featureNames = headers.slice(0, -1);
  const targetName = headers[headers.length - 1];
  const targetValues = rawRows.map((r) => r[r.length - 1]);
  const uniqueTargets = Array.from(new Set(targetValues));

  const isBinaryClassification =
    uniqueTargets.length === 2 &&
    uniqueTargets.every((v) => v === 0 || v === 1);

  const task = isBinaryClassification ? 'classification' : 'regression';
  const featureLabels: Record<string, string> = {};
  for (const f of featureNames) {
    featureLabels[f] = f;
  }

  const points: DataPoint[] = rawRows.map((row, idx) => {
    const features: Record<string, number> = {};
    featureNames.forEach((f, cIdx) => {
      features[f] = row[cIdx];
    });
    return {
      id: `csv-${idx}`,
      features,
      target: row[row.length - 1],
    };
  });

  return {
    dataset: {
      id: `custom-${Date.now()}`,
      name: fileName.replace(/\.csv$/i, '') || '自訂上傳數據集',
      subtitle: `${featureNames.length} 維自訂 CSV · ${task === 'classification' ? '二元分類' : '連續迴歸'}`,
      task,
      description: `由使用者匯入的 ${rawRows.length} 筆數值資料集，以「${targetName}」作為監督式預測目標。`,
      featureNames,
      featureLabels,
      targetLabel: targetName,
      classLabels: task === 'classification' ? ['類別 0', '類別 1'] : undefined,
      defaultXFeature: featureNames[0],
      defaultYFeature: featureNames[1] ?? featureNames[0],
      isSynthetic: false,
      points,
    },
  };
}
