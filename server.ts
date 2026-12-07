import "dotenv/config";
import express from "express";
import type { Request, Response } from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, Type } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const PRIMARY_MODEL = "gemini-4-hydrogen";
const SECONDARY_MODEL = "gemini-3-flash-preview";
const TERTIARY_MODEL = "gemini-2.5-flash";

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    throw new Error("尚未設定 GEMINI_API_KEY，請於 Settings > Secrets 面板確認金鑰。");
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

function isTransientError(err: unknown): boolean {
  const raw = err instanceof Error ? err.message : String(err);
  return (
    raw.includes("503") ||
    raw.includes("UNAVAILABLE") ||
    raw.includes("high demand") ||
    raw.includes("500") ||
    raw.includes("INTERNAL")
  );
}

async function generateContentWithRetry(
  ai: GoogleGenAI,
  request: Omit<Parameters<GoogleGenAI["models"]["generateContent"]>[0], "model">
) {
  const attempts: { model: string; delayMs: number }[] = [
    { model: PRIMARY_MODEL, delayMs: 0 },
    { model: SECONDARY_MODEL, delayMs: 150 },
    { model: TERTIARY_MODEL, delayMs: 150 },
  ];

  let lastError: unknown;
  for (let i = 0; i < attempts.length; i++) {
    const { model, delayMs } = attempts[i];
    if (delayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
    try {
      return await ai.models.generateContent({
        ...request,
        model,
      });
    } catch (err) {
      lastError = err;
      if (!isTransientError(err) || i === attempts.length - 1) {
        throw err;
      }
    }
  }
  throw lastError;
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes("GEMINI_API_KEY")) {
    return { status: 400, message: raw };
  }
  if (raw.includes("PERMISSION_DENIED") || raw.includes("API_KEY_INVALID") || raw.includes("403")) {
    return {
      status: 403,
      message: "Gemini API 金鑰無效或權限不足，請在 Settings > Secrets 面板檢查您的 API Key。",
    };
  }
  if (raw.includes("RESOURCE_EXHAUSTED") || raw.includes("429")) {
    return {
      status: 429,
      message: "AI 分析請求頻率已達目前配額上限，請稍候再試。",
    };
  }
  if (raw.includes("503") || raw.includes("UNAVAILABLE") || raw.includes("high demand")) {
    // Return 500 instead of 503 so reverse-proxy error_page 503 does not replace JSON with HTML
    return {
      status: 500,
      message: "目前 AI 伺服器瞬時流量較高，請稍候幾秒後再點擊重試。",
    };
  }
  return { status: 500, message: `AI 分析服務暫時發生錯誤：${raw}` };
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  // 1. Dataset Diagnostic & Recommendation Endpoint
  app.post("/api/ai/analyze-data", async (req: Request, res: Response) => {
    try {
      const { datasetName, task, description, featureLabels, stats, sampleRows } = req.body ?? {};
      if (!datasetName || !task || !stats) {
        res.status(400).json({ error: "缺少必要的数据集摘要欄位。" });
        return;
      }

      const ai = getGeminiClient();
      const prompt = `
你是一位嚴謹且善於引導的「監督式學習資料科學導師」。請以繁體中文深入分析使用者目前整理的數據集，並給出清楚、可執行的前處理與建模建議。

數據集名稱：${String(datasetName).slice(0, 120)}
任務類型：${task === "classification" ? "二元分類 (Classification)" : "連續數值迴歸 (Regression)"}
說明：${String(description ?? "").slice(0, 400)}
特徵名稱與標籤：${JSON.stringify(featureLabels ?? {})}
統計摘要（筆數、均值、標準差、最大最小值、與目標皮爾森相關係數）：
${JSON.stringify(stats, null, 2).slice(0, 3500)}
抽樣資料列（前 6 筆）：
${JSON.stringify(sampleRows ?? [], null, 2).slice(0, 1800)}

請輸出結構化 JSON，語氣專業精準、避免空洞誇飾，直接針對特徵尺度差異、類別平衡（或目標偏態）、相關性強弱、是否需要標準化以及最適合從哪個模型與超參數開始實驗給出具體指導。
      `.trim();

      const response = await generateContentWithRetry(ai, {
        contents: prompt,
        config: {
          systemInstruction:
            "你是監督式學習教育與數據分析助手，所有回答一律使用繁體中文，內容需嚴謹對應使用者提供的統計數據，不可編造未出現的欄位或數值。",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              summary: {
                type: Type.STRING,
                description: "2-3 句總結此數據集結構、難度與核心分佈特性。",
              },
              dataQualityNotes: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "2-4 點關於尺度落差、資料量、類別平衡或雜訊風險的具體觀察。",
              },
              featureInsights: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "2-4 點關於各特徵與目標相關性及潛在交互作用的洞察。",
              },
              recommendedModel: {
                type: Type.STRING,
                description: "最適合優先實測的監督式模型名稱與原因。",
              },
              recommendedSettings: {
                type: Type.STRING,
                description: "建議開啟/關閉標準化與初始超參數設定（例如 K 值、樹深度或 C/gamma）。",
              },
              learningTips: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "2-3 個引導學習者在此實驗室動手驗證的觀察問題。",
              },
            },
          },
        },
      });

      const parsed = JSON.parse((response.text ?? "{}").trim());
      res.json(parsed);
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // 2. Model Prediction Logic & Overfitting Diagnosis Endpoint
  app.post("/api/ai/explain-prediction", async (req: Request, res: Response) => {
    try {
      const {
        datasetName,
        task,
        modelName,
        hyperparameters,
        standardized,
        metrics,
        featureImportance,
        selectedPoint,
      } = req.body ?? {};

      if (!modelName || !metrics) {
        res.status(400).json({ error: "缺少模型狀態與評估指標資訊。" });
        return;
      }

      const ai = getGeminiClient();
      const prompt = `
請擔任「監督式學習模型邏輯解析專家」，使用繁體中文向學習者解析目前模型訓練後的行為邏輯與特定樣本預測原因。

實驗環境：
- 數據集：${String(datasetName ?? "")}（${task === "classification" ? "分類任務" : "迴歸任務"}）
- 使用模型：${String(modelName)}
- 特徵 Z-Score 標準化：${standardized ? "已開啟" : "未開啟"}
- 目前超參數設定：${JSON.stringify(hyperparameters ?? {})}
- 訓練與測試表現指標：${JSON.stringify(metrics)}
- 特徵重要度排序：${JSON.stringify(featureImportance ?? [])}
- 選定探針樣本與模型局部推論拆解：${JSON.stringify(selectedPoint ?? null)}

請以清晰易懂且具備數學直覺的方式解析：
1. 目前是欠擬合、最佳擬合還是過擬合？（根據訓練與測試分數差距判斷）
2. 此超參數設定如何塑造目前的決策邊界或擬合曲線？
3. 針對選定探針樣本（若有提供），解釋模型究竟是如何一步步算出該預測結果的。
4. 建議學習者下一步可以微調哪個超參數並觀察什麼現象。
      `.trim();

      const response = await generateContentWithRetry(ai, {
        contents: prompt,
        config: {
          systemInstruction:
            "你是監督式學習教學導師，專精於白箱化解釋模型決策邏輯、偏差-變異權衡與局部特徵歸因，請以繁體中文精準回覆。",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              headline: {
                type: Type.STRING,
                description: "一句話精簡概括當前模型狀態（例如：RBF 核適度貼合彎月邊界，泛化表現穩健）。",
              },
              overfittingDiagnosis: {
                type: Type.STRING,
                description: "比對訓練集與測試集分數落差，明確判斷屬於欠擬合、良好泛化或過擬合及其原因。",
              },
              modelLogicBreakdown: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: "3-4 條拆解該演算法在此超參數與標準化設定下的內部決策機制。",
              },
              pointReasoning: {
                type: Type.STRING,
                description: "針對選定測試探針樣本的具體推論邏輯白話與數學解析。",
              },
              nextExperimentSuggestion: {
                type: Type.STRING,
                description: "具體的下一步調參對照實驗建議。",
              },
            },
          },
        },
      });

      const parsed = JSON.parse((response.text ?? "{}").trim());
      res.json(parsed);
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // 3. Context-Aware Interactive Tutor Chat Endpoint
  app.post("/api/ai/tutor", async (req: Request, res: Response) => {
    try {
      const { question, history, experimentContext } = req.body ?? {};
      if (!question || typeof question !== "string" || question.trim().length === 0) {
        res.status(400).json({ error: "請輸入您想詢問的問題。" });
        return;
      }
      if (question.length > 2000) {
        res.status(400).json({ error: "問題長度請勿超過 2000 字元。" });
        return;
      }

      const ai = getGeminiClient();
      const historyLines = Array.isArray(history)
        ? history
            .slice(-6)
            .map(
              (m: { role?: string; text?: string }) =>
                `${m.role === "user" ? "學習者" : "導師"}：${String(m.text ?? "").slice(0, 600)}`
            )
            .join("\n")
        : "";

      const prompt = `
【學習者當前實驗室即時狀態】
${JSON.stringify(experimentContext ?? {}, null, 2).slice(0, 3000)}

${historyLines ? `【近期對話紀錄】\n${historyLines}\n` : ""}
【學習者最新提問】
${question.trim()}
      `.trim();

      const response = await generateContentWithRetry(ai, {
        contents: prompt,
        config: {
          systemInstruction:
            "你是「SupervisedLab 監督式學習導師」。請用繁體中文回答學習者的問題，善用目前實驗室數據集、模型指標與超參數現況做實例舉證，回答保持條理分明、段落簡潔（200-350字內為主），不輸出空泛客套話。",
        },
      });

      res.json({ reply: response.text ?? "目前無法產生解析，請稍後再試。" });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV === "production") {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("/{*splat}", (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`SupervisedLab server running on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
