import type { HyperparameterValues, ModelId, ModelMetadata } from './types';

export const MODELS_CATALOG: ModelMetadata[] = [
  {
    id: 'logistic',
    name: '羅吉斯迴歸',
    englishName: 'Logistic Regression',
    supportedTasks: ['classification'],
    summary:
      '透過線性加權與 Sigmoid 函數將特徵組合映射到 0 到 1 之間的機率，是最經典且具高度可解釋性的線性分類器。',
    formula: 'P(y=1 | x) = 1 / (1 + exp(-(w · x + b)))',
    formulaCaption: '損失函數採用二元交叉熵並加上 L2 正則化懲罰項 (1 / C) ||w||²',
    intuition:
      '想像在特徵空間畫出一條直線（或超平面），離直線越遠的點信心度越接近 0% 或 100%，正則化則避免權重無限膨脹。',
    bestFor: ['線性可分問題', '需要機率輸出與明確特徵權重解釋', '高維度稀疏特徵基準模型'],
    caveats: ['無法直接切分雙月或同心圓等非線性邊界', '對特徵尺度敏感，建議開啟 Z-Score 標準化'],
    scalingSensitive: true,
    hyperparameters: [
      {
        key: 'cReg',
        label: '正則化倒數 C',
        symbol: 'C',
        min: 0.05,
        max: 10,
        step: 0.05,
        defaultValue: 1.5,
        description: 'C 越大代表正則化越弱、模型越貼合訓練點；C 越小則強迫權重平滑以防過擬合。',
      },
      {
        key: 'learningRate',
        label: '梯度下降學習率',
        symbol: 'η',
        min: 0.05,
        max: 1.5,
        step: 0.05,
        defaultValue: 0.45,
        description: '每次權重更新的步長；太小收斂緩慢，太大可能導致損失震盪。',
      },
      {
        key: 'epochs',
        label: '訓練迭代輪數',
        symbol: 'Epochs',
        min: 10,
        max: 250,
        step: 10,
        defaultValue: 120,
        unit: '次',
        description: '梯度下降完整掃描訓練集的次數，可配合播放模式觀察邊界逐步收斂。',
      },
    ],
  },
  {
    id: 'knn',
    name: 'K-近鄰演算法',
    englishName: 'K-Nearest Neighbors',
    supportedTasks: ['classification', 'regression'],
    summary:
      '無需顯式參數訓練的惰性學習法（Lazy Learning），直接查詢特徵空間中距離最近的 K 個訓練樣本來進行投票或平均。',
    formula: 'ŷ(x) = mode / mean { y_i : x_i ∈ N_K(x) }',
    formulaCaption: '採用 Minkowski 距離 d(x, x_i) = (Σ |x_j - x_{i,j}|^p)^(1/p)',
    intuition:
      '「近朱者赤，近墨者黑」——觀察測試點周圍最近的 K 位鄰居，K=1 時邊界極度曲折敏感，K 變大則邊界逐漸平滑。',
    bestFor: ['形狀不規則的非線性分佈', '直覺易懂的局部相似度推論', '中小型數值資料集'],
    caveats: ['極度依賴特徵標準化，尺度大的特徵會主導距離計算', '高維空間容易遭遇維度災難'],
    scalingSensitive: true,
    hyperparameters: [
      {
        key: 'k',
        label: '鄰居數量',
        symbol: 'K',
        min: 1,
        max: 25,
        step: 1,
        defaultValue: 5,
        unit: '個',
        description: 'K=1 最容易對雜訊過擬合；增大 K 可降低變異數但可能抹除局部細節。',
      },
      {
        key: 'distanceWeighted',
        label: '距離反比加權',
        symbol: 'Weight',
        min: 0,
        max: 1,
        step: 1,
        defaultValue: 1,
        format: (v) => (v >= 0.5 ? '距離加權' : '等權重'),
        description: '開啟後，越靠近查詢點的鄰居擁有更高的投票或平均權重 (1 / d)。',
      },
      {
        key: 'pNorm',
        label: '距離範數',
        symbol: 'p',
        min: 1,
        max: 3,
        step: 1,
        defaultValue: 2,
        format: (v) => (v === 1 ? 'p=1 (曼哈頓)' : v === 2 ? 'p=2 (歐幾里得)' : 'p=3 (Minkowski)'),
        description: 'p=1 沿座標軸走格線距離；p=2 為直線歐氏距離。',
      },
    ],
  },
  {
    id: 'decision_tree',
    name: 'CART 決策樹',
    englishName: 'Decision Tree',
    supportedTasks: ['classification', 'regression'],
    summary:
      '透過遞迴尋找最佳特徵切分閾值，將特徵空間分割成許多正交矩形區域，形成人類可直接閱讀的 if-else 決策規則樹。',
    formula: 'Gini(D) = 1 - Σ p_k²  |  MSE(D) = (1/n) Σ (y_i - ȳ)²',
    formulaCaption: '分類以基尼不純度下降最大化為準，迴歸則以變異數縮減最大化為準',
    intuition:
      '像玩「20 個問題」猜謎遊戲，每一步都問一個最能把混雜樣本乾淨分開的門檻條件，垂直與水平切線交替出現。',
    bestFor: ['規則可解釋性要求高的決策場景', '不需要特徵標準化', '同時處理非線性與交互作用'],
    caveats: ['深度過深時極易過擬合單一樣本', '對角線斜邊界需要階梯狀大量切分才能逼近'],
    scalingSensitive: false,
    hyperparameters: [
      {
        key: 'maxDepth',
        label: '最大樹深度',
        symbol: 'max_depth',
        min: 1,
        max: 10,
        step: 1,
        defaultValue: 4,
        unit: '層',
        description: '限制樹向下分裂的最大層數，是控制決策樹過擬合最直接的煞車閥。',
      },
      {
        key: 'minSamplesLeaf',
        label: '葉節點最小樣本',
        symbol: 'min_leaf',
        min: 1,
        max: 20,
        step: 1,
        defaultValue: 3,
        unit: '筆',
        description: '確保每個終端葉節點至少包含指定數量的訓練樣本，抑制極端孤立雜訊。',
      },
    ],
  },
  {
    id: 'random_forest',
    name: '隨機森林',
    englishName: 'Random Forest',
    supportedTasks: ['classification', 'regression'],
    summary:
      '結合 Bagging 自助抽樣與多棵獨立決策樹的集成學習方法（Ensemble），透過群體投票或平均大幅降低單棵樹的高變異數。',
    formula: 'ŷ(x) = (1 / B) Σ_{b=1..B} T_b(x)',
    formulaCaption: '每棵樹 T_b 在隨機抽樣樣本與隨機子特徵下訓練，最後彙整預測',
    intuition:
      '單棵決策樹容易偏執於某些雜訊切線，但讓數十棵各看不同抽樣視角的樹一起投票，邊界會變得更穩健且不易過擬合。',
    bestFor: ['表格型數據最穩健的首選基準', '自動輸出穩定特徵重要度', '降低單一決策樹變異數'],
    caveats: ['模型體積較大、單筆路徑不如單棵決策樹容易一眼看穿', '樹的數量過少時不穩定'],
    scalingSensitive: false,
    hyperparameters: [
      {
        key: 'nEstimators',
        label: '決策樹數量',
        symbol: 'n_trees',
        min: 3,
        max: 45,
        step: 2,
        defaultValue: 15,
        unit: '棵',
        description: '森林中的子樹數量；越多越能平滑預測機率並降低隨機波動。',
      },
      {
        key: 'maxDepth',
        label: '單樹最大深度',
        symbol: 'max_depth',
        min: 1,
        max: 9,
        step: 1,
        defaultValue: 5,
        unit: '層',
        description: '控制每棵基學習器的表達複雜度。',
      },
      {
        key: 'subsampleRatio',
        label: 'Bootstrap 抽樣率',
        symbol: 'sample',
        min: 0.4,
        max: 1.0,
        step: 0.1,
        defaultValue: 0.8,
        format: (v) => `${Math.round(v * 100)}%`,
        description: '每棵樹訓練時抽取訓練集的比例，適度多樣化可提升集成增益。',
      },
    ],
  },
  {
    id: 'rbf_svm',
    name: 'RBF 核支持向量機',
    englishName: 'Kernel SVM (RBF)',
    supportedTasks: ['classification'],
    summary:
      '利用高斯徑向基核函數（RBF Kernel）將原始特徵隱式映射到高維空間，再找出具有最大分類安全邊距（Margin）的平滑決策邊界。',
    formula: 'K(x, x_i) = exp(-γ ||x - x_i||²)',
    formulaCaption: '決策函數 f(x) = Σ α_i y_i K(x, x_i) + b，僅由邊界附近的支持向量決定',
    intuition:
      '像是在每個重要樣本點放置一座高斯小山丘，γ 決定山丘的寬窄：γ 太大只影響極小半徑（形成孤島過擬合），γ 適中則產生柔順的彎曲邊界。',
    bestFor: ['雙月、同心圓等中小型複雜非線性邊界', '追求最大安全邊距的泛化能力', '高維空間分類'],
    caveats: ['對超參數 C 與 γ 的搭配極度敏感', '必須配合特徵標準化才能維持各維度等向性'],
    scalingSensitive: true,
    hyperparameters: [
      {
        key: 'gamma',
        label: '核函數寬度係數',
        symbol: 'γ',
        min: 0.1,
        max: 8.0,
        step: 0.1,
        defaultValue: 1.8,
        description: 'γ 越大，單一樣本的影響範圍越窄，邊界越容易圍繞訓練點形成小島（過擬合）。',
      },
      {
        key: 'cReg',
        label: '誤分類懲罰 C',
        symbol: 'C',
        min: 0.1,
        max: 10.0,
        step: 0.1,
        defaultValue: 2.0,
        description: 'C 越大代表對誤分類容忍度越低（硬邊界）；C 越小允許較寬鬆的安全邊距。',
      },
    ],
  },
  {
    id: 'poly_ridge',
    name: '多項式嶺迴歸',
    englishName: 'Polynomial Ridge Regression',
    supportedTasks: ['regression'],
    summary:
      '將原始輸入特徵擴展為高階多項式基底（1, x, x², x³, ...），並以 L2 嶺正則化（Ridge）穩定求解係數，兼顧曲線擬合與防過擬合。',
    formula: 'min_w ||Φ(x)w - y||² + α ||w||²',
    formulaCaption: '閉式正規方程解 w = (ΦᵀΦ + αI)⁻¹ Φᵀy',
    intuition:
      '階數 d=1 是直線擬合；提高階數能讓曲線彎曲貼合資料走勢，但階數過高會讓曲線劇烈震盪，此時調大 α 能把過度擺動的權重拉回來。',
    bestFor: ['連續非線性趨勢建模', '經典展示欠擬合 / 過擬合與 L2 正則化', '物理與工程迴歸曲線'],
    caveats: ['高階多項式在資料範圍外的外推（Extrapolation）極易發散', '特徵數多時計算量隨階數指數成長'],
    scalingSensitive: true,
    hyperparameters: [
      {
        key: 'degree',
        label: '多項式最高階數',
        symbol: 'd',
        min: 1,
        max: 10,
        step: 1,
        defaultValue: 3,
        unit: '階',
        description: 'd=1 為線性直線；d≥2 可捕捉彎曲趨勢；d 過高容易擬合雜訊震盪。',
      },
      {
        key: 'alpha',
        label: 'L2 嶺正則化強度',
        symbol: 'α',
        min: 0.0,
        max: 5.0,
        step: 0.05,
        defaultValue: 0.1,
        description: '懲罰過大的高階係數；α=0 退化為一般最小平方法，增大 α 可抑制過擬合震盪。',
      },
    ],
  },
];

export function getModelMetadata(modelId: ModelId): ModelMetadata {
  return MODELS_CATALOG.find((m) => m.id === modelId) ?? MODELS_CATALOG[0];
}

export function getDefaultHyperparameters(modelId: ModelId): HyperparameterValues {
  const meta = getModelMetadata(modelId);
  const values: HyperparameterValues = {};
  for (const hp of meta.hyperparameters) {
    values[hp.key] = hp.defaultValue;
  }
  return values;
}
