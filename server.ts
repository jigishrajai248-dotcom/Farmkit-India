import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json({ limit: "20mb" }));

// Resolve Gemini API key cleanly across standard server environment variable names
function resolveGeminiApiKey(): string {
  return (
    process.env.API_KEY ||
    process.env.GEMINI_API_KEY ||
    ""
  ).trim();
}

const GEMINI_API_KEY = resolveGeminiApiKey();

if (!GEMINI_API_KEY) {
  console.warn("[Gemini] Warning: API_KEY / GEMINI_API_KEY is not set in environment.");
}

// Initialize official @google/genai SDK client (server-side only)
let cachedApiKey = GEMINI_API_KEY;
let ai = new GoogleGenAI({
  apiKey: cachedApiKey,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

function getGeminiClient(): GoogleGenAI {
  const activeKey = resolveGeminiApiKey();
  if (!activeKey) {
    throw new Error("Missing API_KEY / GEMINI_API_KEY environment variable on server.");
  }
  if (activeKey !== cachedApiKey) {
    cachedApiKey = activeKey;
    ai = new GoogleGenAI({
      apiKey: activeKey,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return ai;
}

// Dedicated v1beta client for Gemini 3.8 TTS (required by @google/genai >= 3.0.0)
let cachedTtsApiKey = GEMINI_API_KEY;
let ttsAi = new GoogleGenAI({
  apiKey: cachedTtsApiKey,
  apiVersion: "v1beta",
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});
let geminiTtsCooldownUntil = 0;

function getTtsGeminiClient(): GoogleGenAI | null {
  const activeKey = resolveGeminiApiKey();
  if (!activeKey) return null;
  if (activeKey !== cachedTtsApiKey) {
    cachedTtsApiKey = activeKey;
    geminiTtsCooldownUntil = 0;
    ttsAi = new GoogleGenAI({
      apiKey: activeKey,
      apiVersion: "v1beta",
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return ttsAi;
}

function parseQuotaRetryCooldownMs(err: any): number {
  const msg = String(err?.message || "");
  // Match Google RPC retryDelay like "19050s" or "Please retry in 5h17m30s"
  const secMatch = msg.match(/"retryDelay"\s*:\s*"(\d+)s"/i);
  if (secMatch) {
    const secs = parseInt(secMatch[1], 10);
    if (Number.isFinite(secs) && secs > 0) {
      return Math.min(Math.max(secs * 1000, 60_000), 6 * 60 * 60 * 1000);
    }
  }
  const hmsMatch = msg.match(/retry in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?/i);
  if (hmsMatch && (hmsMatch[1] || hmsMatch[2] || hmsMatch[3])) {
    const hours = parseInt(hmsMatch[1] || "0", 10);
    const mins = parseInt(hmsMatch[2] || "0", 10);
    const secs = parseFloat(hmsMatch[3] || "0");
    const totalMs = (hours * 3600 + mins * 60 + secs) * 1000;
    if (Number.isFinite(totalMs) && totalMs > 0) {
      return Math.min(Math.max(totalMs, 60_000), 6 * 60 * 60 * 1000);
    }
  }
  // Default 30-minute cooldown on quota exhaustion
  return 30 * 60 * 1000;
}

// Active valid models from @google/genai (plain minimal generateContent, no thinkingConfig)
// Note: models/gemini-2.5-flash returns 404 NOT_FOUND ("no longer available to new users") on this project key.
const CANDIDATE_MODELS = [
  "gemini-3.1-flash-lite",
  "gemini-4-hydrogen",
];

// Generous timeout so valid model responses under load are never killed prematurely
const SINGLE_CALL_TIMEOUT_MS = 30_000;

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`${label} timed out after ${timeoutMs}ms`));
    }, timeoutMs);
    promise.then(
      (val) => {
        clearTimeout(timer);
        resolve(val);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

function serializeRawError(err: any): string {
  if (!err) return "Unknown error";
  try {
    const plain: Record<string, any> = {};
    for (const key of Object.getOwnPropertyNames(err)) {
      plain[key] = err[key];
    }
    return JSON.stringify(plain);
  } catch {
    return String(err?.message || err);
  }
}

function buildPlainConfig(baseConfig?: any) {
  if (!baseConfig || !baseConfig.systemInstruction) {
    return undefined;
  }
  return {
    systemInstruction: baseConfig.systemInstruction,
  };
}

function isTransientError(err: any): boolean {
  const status = Number(err?.status || err?.code || 0);
  const msg = String(err?.message || "").toLowerCase();
  return (
    status === 503 ||
    status === 429 ||
    status === 502 ||
    status === 504 ||
    msg.includes("503") ||
    msg.includes("unavailable") ||
    msg.includes("high demand") ||
    msg.includes("spikes in demand") ||
    msg.includes("overloaded") ||
    msg.includes("timed out")
  );
}

// Execute plain, minimal @google/genai generateContent with smart transient 503 auto-retry & model fallback
async function callGeminiWithFallback(params: {
  contents: any;
  config?: any;
}): Promise<{ text: string; modelUsed: string }> {
  const client = getGeminiClient();
  const plainConfig = buildPlainConfig(params.config);
  let lastError: any = null;

  // Attempt up to 3 quick retries on primary model if experiencing transient 503 demand spikes, then fallback model
  const attemptPlan = [
    { model: "gemini-3.1-flash-lite", delayBeforeMs: 0 },
    { model: "gemini-3.1-flash-lite", delayBeforeMs: 800 },
    { model: "gemini-4-hydrogen", delayBeforeMs: 0 },
    { model: "gemini-3.1-flash-lite", delayBeforeMs: 1400 },
  ];

  for (const step of attemptPlan) {
    if (step.delayBeforeMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, step.delayBeforeMs));
    }

    try {
      const response = await withTimeout(
        client.models.generateContent({
          model: step.model,
          contents: params.contents,
          ...(plainConfig ? { config: plainConfig } : {}),
        }),
        SINGLE_CALL_TIMEOUT_MS,
        `generateContent(${step.model})`
      );

      if (response && response.text && response.text.trim()) {
        return { text: response.text, modelUsed: step.model };
      }
      throw new Error(`Empty response from ${step.model}`);
    } catch (err: any) {
      lastError = err;
      const message = String(err?.message || err).slice(0, 180);
      console.warn(`[Gemini] ${step.model} attempt failed:`, message);

      // If non-transient client error (e.g. 400 invalid image), stop retrying immediately
      if (!isTransientError(err)) {
        break;
      }
    }
  }

  throw lastError || new Error("AI service temporarily busy. Please try again.");
}

// Stream wrapper delegating cleanly to plain generateContent
async function streamGeminiWithFallback(params: {
  contents: any;
  config?: any;
  onChunk: (chunkText: string) => void;
  isAborted?: () => boolean;
}): Promise<{ fullText: string; modelUsed: string }> {
  const result = await callGeminiWithFallback({
    contents: params.contents,
    config: params.config,
  });
  if (!params.isAborted?.()) {
    params.onChunk(result.text);
  }
  return { fullText: result.text, modelUsed: result.modelUsed };
}

// Helper for Seller Direct Chat fallback when network/quota is saturated
function generateFallbackSellerReply(message: string, item: any, language: string = "hi"): string {
  const q = (message || "").toLowerCase().trim();
  const isLatinScript = !/[\u0900-\u097F]/.test(message);
  const sellerName = item?.seller?.name || item?.seller?.companyName || "विक्रेता";
  const sellerPhone = item?.seller?.phone || "+91 98765 43210";
  const itemTitle = item?.title || "उत्पाद";
  const itemPrice = item?.price ? Number(item.price).toLocaleString("en-IN") : "वाजिब";
  const isNegotiable = !!item?.isNegotiable;
  const isCompany = !!item?.seller?.isVerifiedCompany;

  if (language === "en" || (isLatinScript && language !== "gu" && language !== "pa")) {
    if (q.includes("available") || q.includes("hai") || q.includes("mil") || q.includes("stock")) {
      return `Yes, "${itemTitle}" is 100% available with me right now! You can inspect it directly at our location or place the order. Feel free to call me on ${sellerPhone}.`;
    }
    if (q.includes("price") || q.includes("rate") || q.includes("discount") || q.includes("kam") || q.includes("kitna") || q.includes("dam") || q.includes("bhav") || q.includes("rupaye")) {
      if (isNegotiable) {
        return `Hello! The listed price is ₹${itemPrice}. Since you are genuinely interested, a small fair discount is possible if you pick it up directly or finalize today. Call me on ${sellerPhone} so we can discuss and fix the final rate.`;
      }
      return `The listed price of ₹${itemPrice} is already kept very reasonable and fair considering the pristine condition and genuine quality. You can check it in person anytime.`;
    }
    if (q.includes("deliver") || q.includes("kahan") || q.includes("where") || q.includes("address") || q.includes("location") || q.includes("transport") || q.includes("village") || q.includes("bhejo")) {
      return `We are based at ${item?.seller?.village || "our hub"}. We can easily arrange direct delivery/transport to your village or farm, or you can come for direct pickup. Call ${sellerPhone} for live location pin.`;
    }
    if (q.includes("condition") || q.includes("kharab") || q.includes("test") || q.includes("working") || q.includes("engine") || q.includes("problem") || q.includes("chalega")) {
      return `It is in absolute top running condition with zero faults. You are warmly welcome to inspect, test-run, and verify everything to your full satisfaction before taking delivery.`;
    }
    if (q.includes("bill") || q.includes("paper") || q.includes("rc") || q.includes("warranty") || q.includes("guarantee") || q.includes("gst")) {
      return isCompany
        ? `Yes! You will receive an official GST invoice, manufacturer warranty certificate, and all eligible government subsidy documentation with this purchase.`
        : `Yes, all original paperwork, bill copy, and valid ownership documents are fully intact and will be handed over to you immediately upon purchase.`;
    }
    return `Hello! Thank you for inquiring about "${itemTitle}". Regarding your question "${message}": Everything is genuine and ready for handover at ₹${itemPrice}. You can ask any more questions here or directly call me at ${sellerPhone}.`;
  }

  if (q.includes("उपलब्ध") || q.includes("स्टॉक") || q.includes("मिलेगा") || q.includes("है क्या") || q.includes("hai")) {
    return `हाँ भाईसाहब! "${itemTitle}" मेरे पास पूरी तरह उपलब्ध और तैयार है। आप चाहें तो ऐप से सीधे ऑर्डर कर सकते हैं या मुझे ${sellerPhone} पर कॉल करके देख सकते हैं।`;
  }

  if (q.includes("कीमत") || q.includes("दाम") || q.includes("रेट") || q.includes("कम") || q.includes("मोलभाव") || q.includes("डिस्काउंट") || q.includes("रुपये") || q.includes("छूट")) {
    if (isNegotiable) {
      return `राम-राम भाईजी! लिस्टेड कीमत ₹${itemPrice} है। अगर आप खुद आकर सामान देखते हैं और तुरंत फाइनल करते हैं, तो थोड़ी बहुत वाजिब गुंजाइश बन जाएगी। आप ${sellerPhone} पर बात कर लीजिए।`;
    }
    return `भाईसाहब, ₹${itemPrice} पहले से ही बिल्कुल सही और तय दाम रखा है। सामान की स्थिति एकदम नई जैसी है और बाजार से काफी सस्ता है।`;
  }

  if (q.includes("पहुंचा") || q.includes("डिलीवरी") || q.includes("कहाँ") || q.includes("पता") || q.includes("गाँव") || q.includes("खेत") || q.includes("लोकेशन") || q.includes("ट्रांसपोर्ट")) {
    return `जी, हम ${item?.seller?.village || "हमारे फार्म/डिपो"} पर हैं। अगर आप पास में हैं तो आकर देख सकते हैं, या आपके गाँव/खेत तक 2-3 दिन में सुरक्षित ट्रांसपोर्ट से भिजवा दिया जाएगा। फोन (${sellerPhone}) करके लोकेशन ले सकते हैं।`;
  }

  if (q.includes("हालत") || q.includes("खराबी") || q.includes("कंडीशन") || q.includes("चलाकर") || q.includes("टेस्ट") || q.includes("इंजन") || q.includes("समस्या")) {
    return `चीज एकदम चालू और दुरुस्त हालत में है भाईजी। इसमें कोई भी खराबी या तकनीकी कमी नहीं है। आप खुद आकर स्टार्ट करके और चलाकर पूरी तसल्ली करने के बाद ही लें।`;
  }

  if (q.includes("बिल") || q.includes("कागजात") || q.includes("आरसी") || q.includes("वारंटी") || q.includes("गारंटी") || q.includes("सब्सिडी")) {
    return isCompany
      ? `जी बिल्कुल! कंपनी का पक्का GST बिल, आधिकारिक वारंटी कार्ड और सरकारी सब्सिडी के पूरे दस्तावेज साथ दिए जाएंगे।`
      : `हाँ जी, सभी ओरिजिनल कागजात और रसीद हमारे पास सुरक्षित हैं। सौदा पक्का होते ही सभी दस्तावेज आपके सुपुर्द कर दिए जाएंगे।`;
  }

  return `नमस्कार भाईसाहब! मैं ${sellerName} बोल रहा हूँ। आपके सवाल "${message}" के संदर्भ में: "${itemTitle}" की स्थिति एकदम बढ़िया है और कीमत ₹${itemPrice} है। आप मुझे बेझिझक ${sellerPhone} पर फोन भी कर सकते हैं या यहाँ जो भी पूछना चाहें पूछें।`;
}

// API Routes
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", time: new Date().toISOString() });
});

// In-memory LRU cache for synthesized TTS clips (speeds up repeated phrases & regional languages)
interface TtsCacheEntry {
  buffer: Buffer;
  contentType: string;
}
const ttsAudioCache = new Map<string, TtsCacheEntry>();
const MAX_TTS_CACHE_ITEMS = 120;

const GEMINI_NATIVE_TTS_LANGS: Record<string, string> = {
  or: "Odia (ଓଡ଼ିଆ)",
  sd: "Sindhi (سنڌي)",
  as: "Assamese (অসমীয়া)",
};

// Universal TTS Audio Stream Proxy (guarantees fluent regional voice output on Web & Android WebView APKs)
app.get("/api/tts", async (req, res) => {
  try {
    const rawQ = typeof req.query.q === "string" ? req.query.q.trim() : "";
    if (!rawQ) {
      return res.status(400).json({ error: "Query text (q) is required" });
    }
    const text = rawQ.slice(0, 220);

    const safeLang = (val: unknown, defaultCode: string): string => {
      if (typeof val !== "string") return defaultCode;
      const clean = val.trim().toLowerCase();
      return /^[a-z]{2,5}(-[a-z]{2,4})?$/.test(clean) ? clean : defaultCode;
    };

    const primaryLang = safeLang(req.query.tl, "hi");
    const fallbackLang = safeLang(req.query.fallback, "hi");
    const basePrimary = primaryLang.split("-")[0];

    // Script-aware phonetic fallback detection for Google Translate TTS
    const hasDevanagari = /[\u0900-\u097F]/.test(text);
    const hasPersoArabic = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text);
    const scriptFallback = hasPersoArabic
      ? "ur"
      : hasDevanagari
      ? "hi"
      : basePrimary === "or" || basePrimary === "as"
      ? "bn"
      : fallbackLang;

    const cacheKey = `${basePrimary}|${scriptFallback}|${text}`;
    const cached = ttsAudioCache.get(cacheKey);
    if (cached) {
      res.setHeader("Content-Type", cached.contentType);
      res.setHeader("Cache-Control", "public, max-age=86400");
      res.setHeader("X-Content-Type-Options", "nosniff");
      return res.send(cached.buffer);
    }

    const saveCache = (entry: TtsCacheEntry) => {
      if (ttsAudioCache.size >= MAX_TTS_CACHE_ITEMS) {
        const firstKey = ttsAudioCache.keys().next().value;
        if (firstKey) ttsAudioCache.delete(firstKey);
      }
      ttsAudioCache.set(cacheKey, entry);
    };

    // For languages not natively supported by Google Translate TTS (Odia, Sindhi, Assamese),
    // synthesize authentic native audio via Gemini 3.8 Flash Lite TTS when within quota,
    // and automatically switch to fast phonetic audio during any 429 quota cooldown.
    const ttsClient = GEMINI_NATIVE_TTS_LANGS[basePrimary] ? getTtsGeminiClient() : null;
    if (ttsClient && Date.now() >= geminiTtsCooldownUntil) {
      try {
        const langLabel = GEMINI_NATIVE_TTS_LANGS[basePrimary];
        const geminiTtsPromise = ttsClient.models.generateContent({
          model: "gemini-3.8-flash-lite-tts",
          contents: [
            {
              role: "user",
              parts: [
                {
                  text,
                  speechMetadata: {
                    style: `Clear, warm, natural Indian agricultural advisor speaking fluent ${langLabel}`,
                  },
                } as any,
              ],
            },
          ],
          config: {
            responseModalities: ["AUDIO"],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: "Kore" },
              },
            },
          },
        });

        const timeoutPromise = new Promise<null>((resolve) =>
          setTimeout(() => resolve(null), 5500)
        );

        const ttsResp: any = await Promise.race([geminiTtsPromise, timeoutPromise]);
        const base64Wav = ttsResp?.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
        if (base64Wav) {
          const wavBuffer = Buffer.from(base64Wav, "base64");
          if (wavBuffer.length > 100) {
            saveCache({ buffer: wavBuffer, contentType: "audio/wav" });
            res.setHeader("Content-Type", "audio/wav");
            res.setHeader("Cache-Control", "public, max-age=86400");
            res.setHeader("X-Content-Type-Options", "nosniff");
            return res.send(wavBuffer);
          }
        }
      } catch (geminiTtsErr: any) {
        const errMsg = String(geminiTtsErr?.message || geminiTtsErr || "");
        const status = Number(geminiTtsErr?.status || geminiTtsErr?.code || 0);
        const isQuotaOrRateLimit =
          status === 429 ||
          errMsg.includes("429") ||
          errMsg.includes("RESOURCE_EXHAUSTED") ||
          errMsg.toLowerCase().includes("quota");

        if (isQuotaOrRateLimit) {
          const cooldownMs = parseQuotaRetryCooldownMs(geminiTtsErr);
          geminiTtsCooldownUntil = Date.now() + cooldownMs;
          console.info(
            `[TTS] Gemini TTS quota reached for ${basePrimary}; switching cleanly to phonetic audio fallback for ${Math.round(
              cooldownMs / 60000
            )}m.`
          );
        } else {
          // Brief 2-minute cooldown on transient upstream TTS error before retrying Gemini TTS
          geminiTtsCooldownUntil = Date.now() + 2 * 60 * 1000;
          console.info(`[TTS] Using phonetic audio fallback for ${basePrimary}.`);
        }
      }
    }

    const fetchGoogleTtsAudio = async (langCode: string): Promise<Buffer | null> => {
      const ttsUrl = `https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=${encodeURIComponent(
        langCode
      )}&q=${encodeURIComponent(text)}`;
      const upstream = await fetch(ttsUrl, {
        headers: {
          "User-Agent":
            "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Mobile Safari/537.36",
          Referer: "https://translate.google.com/",
          Accept: "audio/mpeg,audio/*;q=0.9,*/*;q=0.8",
        },
      });
      if (!upstream.ok) return null;
      const arrayBuf = await upstream.arrayBuffer();
      const buf = Buffer.from(arrayBuf);
      return buf.length > 64 ? buf : null;
    };

    const candidates = Array.from(
      new Set([
        ...(GEMINI_NATIVE_TTS_LANGS[basePrimary] ? [scriptFallback] : [primaryLang, scriptFallback]),
        fallbackLang,
        "hi",
        "en",
      ])
    );
    let audioBuffer: Buffer | null = null;
    for (const candidate of candidates) {
      try {
        audioBuffer = await fetchGoogleTtsAudio(candidate);
        if (audioBuffer) break;
      } catch {
        // Try next fallback language code
      }
    }

    if (!audioBuffer) {
      return res.status(502).json({ error: "TTS audio stream unavailable" });
    }

    saveCache({ buffer: audioBuffer, contentType: "audio/mpeg" });
    res.setHeader("Content-Type", "audio/mpeg");
    res.setHeader("Cache-Control", "public, max-age=86400");
    res.setHeader("X-Content-Type-Options", "nosniff");
    return res.send(audioBuffer);
  } catch (error: any) {
    console.warn("TTS proxy error:", error?.message || error);
    return res.status(500).json({ error: "Failed to synthesize TTS audio" });
  }
});

// Live Agmarknet (data.gov.in) APMC Commodity Prices Proxy with in-memory TTL cache
interface MandiCacheEntry {
  records: any[];
  fetchedAt: string;
  expiresAt: number;
}
const mandiApiCache = new Map<string, MandiCacheEntry>();

app.get("/api/mandi/live", async (req, res) => {
  try {
    const rawState = typeof req.query.state === "string" ? req.query.state.trim() : "";
    const stateFilter = /^[a-zA-Z\s&]{2,40}$/.test(rawState) ? rawState : "";
    const parsedLimit = parseInt(String(req.query.limit || "100"), 10);
    const limit = Number.isFinite(parsedLimit)
      ? Math.max(20, Math.min(100, parsedLimit))
      : 100;
    const forceRefresh = req.query.refresh === "1";

    const cacheKey = `${stateFilter.toLowerCase() || "all"}:${limit}`;
    const cached = mandiApiCache.get(cacheKey);
    if (!forceRefresh && cached && Date.now() < cached.expiresAt) {
      return res.json({
        records: cached.records,
        fetchedAt: cached.fetchedAt,
        source: "agmarknet",
        cached: true,
      });
    }

    const apiKey =
      process.env.DATA_GOV_API_KEY ||
      process.env.VITE_DATA_GOV_API_KEY ||
      "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b";

    const params = new URLSearchParams({
      "api-key": apiKey,
      format: "json",
      limit: String(limit),
    });
    if (stateFilter) {
      params.set("filters[state]", stateFilter);
    }

    const endpoint = `https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070?${params.toString()}`;
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 5000);

    try {
      const upstream = await fetch(endpoint, {
        signal: controller.signal,
        headers: {
          Accept: "application/json",
          "User-Agent": "FarmKitIndia/1.0",
        },
      });
      clearTimeout(timeoutId);

      if (!upstream.ok) {
        return res.json({
          records: cached?.records || [],
          fetchedAt: new Date().toISOString(),
          source: cached?.records?.length ? "agmarknet" : "fallback",
        });
      }

      const data: any = await upstream.json();
      const records = Array.isArray(data?.records) ? data.records : [];
      const fetchedAt = new Date().toISOString();

      if (records.length > 0) {
        mandiApiCache.set(cacheKey, {
          records,
          fetchedAt,
          expiresAt: Date.now() + 3 * 60 * 1000,
        });
      }

      return res.json({
        records,
        fetchedAt,
        source: records.length > 0 ? "agmarknet" : "fallback",
      });
    } catch {
      clearTimeout(timeoutId);
      return res.json({
        records: cached?.records || [],
        fetchedAt: new Date().toISOString(),
        source: cached?.records?.length ? "agmarknet" : "fallback",
      });
    }
  } catch {
    return res.json({
      records: [],
      fetchedAt: new Date().toISOString(),
      source: "fallback",
    });
  }
});

interface LanguageMeta {
  name: string;
  nativeName: string;
  script: string;
  toneHint: string;
}

const LANGUAGE_META: Record<string, LanguageMeta> = {
  gu: {
    name: "Gujarati",
    nativeName: "ગુજરાતી",
    script: "Gujarati script (ગુજરાતી લિપિ)",
    toneHint: "Address the farmer warmly as ખેડૂત મિત્ર using natural Gujarati agricultural vocabulary (ખાતર, બિયારણ, પાક સંરક્ષણ, રોગ નિયંત્રણ).",
  },
  hi: {
    name: "Hindi",
    nativeName: "हिन्दी",
    script: "Devanagari script (देवनागरी लिपि)",
    toneHint: "Address the farmer warmly as किसान मित्र using natural Hindi agricultural vocabulary (खाद, बीज, फसल सुरक्षा, रोग नियंत्रण).",
  },
  mr: {
    name: "Marathi",
    nativeName: "मराठी",
    script: "Devanagari script (मराठी देवनागरी लिपि)",
    toneHint: "Address the farmer warmly as शेतकरी बंधू / शेतकरी मित्र using authentic Marathi agricultural terms.",
  },
  sd: {
    name: "Sindhi",
    nativeName: "سنڌي",
    script: "Sindhi Arabic script (سنڌي رسم الخط)",
    toneHint: "Address the farmer respectfully as هاري دوست / سنڌي ڪسان using natural Sindhi agricultural vocabulary.",
  },
  pa: {
    name: "Punjabi",
    nativeName: "ਪੰਜਾਬੀ",
    script: "Gurmukhi script (ਗੁਰਮੁਖੀ ਲਿਪੀ)",
    toneHint: "Address the farmer warmly as ਕਿਸਾਨ ਵੀਰੋ using authentic Punjabi farming terms.",
  },
  bn: {
    name: "Bengali",
    nativeName: "বাংলা",
    script: "Bengali script (বাংলা লিপি)",
    toneHint: "Address the farmer respectfully as কৃষক বন্ধু using clear Bengali agricultural terms.",
  },
  te: {
    name: "Telugu",
    nativeName: "తెలుగు",
    script: "Telugu script (తెలుగు లిపి)",
    toneHint: "Address the farmer warmly as రైతు సోదరా using clear Telugu agricultural terms.",
  },
  ta: {
    name: "Tamil",
    nativeName: "தமிழ்",
    script: "Tamil script (தமிழ் எழுத்து)",
    toneHint: "Address the farmer respectfully as விவசாய தோழரே using clear Tamil agricultural terms.",
  },
  kn: {
    name: "Kannada",
    nativeName: "ಕನ್ನಡ",
    script: "Kannada script (ಕನ್ನಡ ಲಿಪಿ)",
    toneHint: "Address the farmer warmly as ರೈತ ಮಿತ್ರರೇ using natural Kannada agricultural terms.",
  },
  ml: {
    name: "Malayalam",
    nativeName: "മലയാളം",
    script: "Malayalam script (മലയാളം ലിപി)",
    toneHint: "Address the farmer warmly as കർഷക സുഹൃത്തേ using clear Malayalam agricultural terms.",
  },
  or: {
    name: "Odia",
    nativeName: "ଓଡ଼ିଆ",
    script: "Odia script (ଓଡ଼ିଆ ଲିପି)",
    toneHint: "Address the farmer respectfully as କୃଷକ ଭାଇ using natural Odia agricultural terms.",
  },
  as: {
    name: "Assamese",
    nativeName: "অসমীয়া",
    script: "Assamese script (অসমীয়া লিপি)",
    toneHint: "Address the farmer warmly as কৃষক বন্ধু using natural Assamese agricultural terms.",
  },
  ur: {
    name: "Urdu",
    nativeName: "اردو",
    script: "Urdu Nastaliq/Arabic script (اردو)",
    toneHint: "Address the farmer warmly as کسان دوست using natural Urdu agricultural terms.",
  },
  ne: {
    name: "Nepali",
    nativeName: "नेपाली",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer warmly as किसान दाजुभाइ using natural Nepali agricultural terms.",
  },
  bho: {
    name: "Bhojpuri",
    nativeName: "भोजपुरी",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer warmly as किसान भाई using natural Bhojpuri agricultural terms.",
  },
  mai: {
    name: "Maithili",
    nativeName: "मैथिली",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer respectfully as किसान बंधु using natural Maithili agricultural terms.",
  },
  raj: {
    name: "Rajasthani",
    nativeName: "राजस्थानी",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer warmly as किसान भाईजी using natural Rajasthani agricultural terms.",
  },
  bgc: {
    name: "Haryanvi",
    nativeName: "हरियाणवी",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer warmly as किसान भाई using natural Haryanvi agricultural terms.",
  },
  kok: {
    name: "Konkani",
    nativeName: "कोंकणी",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer respectfully as शेतकार भाव using natural Konkani agricultural terms.",
  },
  sa: {
    name: "Sanskrit",
    nativeName: "संस्कृतम्",
    script: "Devanagari script (देवनागरी)",
    toneHint: "Address the farmer respectfully as कृषक मित्र using clear Sanskrit agricultural terms.",
  },
  en: {
    name: "English",
    nativeName: "English",
    script: "English",
    toneHint: "Use clear, warm, practical English tailored for Indian farmers.",
  },
};

function resolveLanguageMeta(languageCode: string = "hi"): LanguageMeta {
  const normalized = String(languageCode || "hi").trim().toLowerCase().split(/[-_]/)[0];
  if (LANGUAGE_META[normalized]) {
    return LANGUAGE_META[normalized];
  }
  let displayName = normalized.toUpperCase();
  try {
    const names = new Intl.DisplayNames(["en"], { type: "language" });
    displayName = names.of(normalized) || displayName;
  } catch {
    // Fallback to uppercase code
  }
  return {
    name: displayName,
    nativeName: displayName,
    script: `${displayName} native script`,
    toneHint: `Address the farmer warmly using natural ${displayName} agricultural vocabulary.`,
  };
}

// Strict 100% active-language pure native script lock for both AI Chatbot and AI Crop Doctor
function getStrictLanguageDirective(languageCode: string = "hi"): string {
  const normalized = String(languageCode || "hi").trim().toLowerCase().split(/[-_]/)[0];
  const meta = resolveLanguageMeta(normalized);
  if (normalized === "en") {
    return `STRICT LANGUAGE LOCK (100% MANDATORY):
Respond 100% in clear, natural English only so Text-to-Speech reads every sentence smoothly. Do not switch into Hindi or any other language. ${meta.toneHint}`;
  }
  return `STRICT LANGUAGE LOCK (100% MANDATORY — HIGHEST PRIORITY):
The user's active app language is ${meta.name} (${meta.nativeName}).
CRITICAL: Respond 100% in the pure native script of ${meta.name} (${meta.script}).
Do NOT insert English words, English headings, English abbreviations, or Roman-script terms inside parentheses—transliterate ALL agricultural, disease, chemical, fertilizer, and measurement unit names directly into ${meta.name}'s native script so the Text-to-Speech voice reads every single word smoothly without skipping.
Even if the user types their question in English or another script, you MUST STILL write 100% of your reply strictly in ${meta.name} (${meta.script}) script!
${meta.toneHint}`;
}

function buildChatSystemInstruction(language: string): string {
  const strictLang = getStrictLanguageDirective(language);
  return `You are Farmkit-India AI, an expert Indian Agriculture Advisor.
${strictLang}
Expertise: Indian crops, fertilizers/organic care, pest/disease dosage, agri-drones/sensors, mandi & govt schemes (PM-Kisan, KCC, PM-KUSUM, PMFBY, i-Khedut).
Speed & Style: Be concise, direct, and actionable (short bullet points, no filler paragraphs, no markdown tables).`;
}

function buildChatPrompt(message: string, history?: any[]): string {
  if (history && Array.isArray(history) && history.length > 0) {
    const formattedHistory = history
      .slice(-4)
      .map((item: any) => {
        const snippet = String(item.text || "").slice(0, 260);
        return `${item.sender === "user" ? "Farmer" : "AI"}: ${snippet}`;
      })
      .join("\n");
    return `Context:\n${formattedHistory}\n\nQuestion: ${message}`;
  }
  return message;
}

// Streaming SSE AI Agriculture Chat Endpoint (/api/ai/chat/stream & /api/gemini/chat/stream)
const handleChatStreamRequest = async (req: express.Request, res: express.Response) => {
  const { message, history, language = "hi" } = req.body;
  if (!message || typeof message !== "string" || !message.trim()) {
    return res.status(400).json({ error: "Message is required" });
  }

  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  let aborted = false;
  res.on("close", () => {
    if (!res.writableEnded) {
      aborted = true;
    }
  });

  const sendEvent = (payload: Record<string, any>) => {
    if (aborted || res.writableEnded) return;
    res.write(`data: ${JSON.stringify(payload)}\n\n`);
    (res as any).flush?.();
  };

  try {
    const systemInstruction = buildChatSystemInstruction(language);
    const prompt = buildChatPrompt(message.trim(), history);

    const result = await streamGeminiWithFallback({
      contents: prompt,
      config: { systemInstruction },
      onChunk: (chunkText) => {
        sendEvent({ chunk: chunkText });
      },
      isAborted: () => aborted,
    });

    sendEvent({ done: true, modelUsed: result.modelUsed });
    if (!res.writableEnded) res.end();
  } catch (error: any) {
    console.error("AI Chat Stream Error:", error?.message || error);
    sendEvent({
      error: error?.message || "AI service temporarily unavailable. Please try again.",
    });
    if (!res.writableEnded) res.end();
  }
};

app.post("/api/ai/chat/stream", handleChatStreamRequest);
app.post("/api/gemini/chat/stream", handleChatStreamRequest);

// Standard JSON AI Agriculture Chat Endpoint (/api/ai/chat & /api/gemini/chat)
const handleChatRequest = async (req: express.Request, res: express.Response) => {
  const { message, history, language = "hi" } = req.body;
  if (!message || typeof message !== "string" || !message.trim()) {
    return res.status(400).json({ error: "Message is required" });
  }

  try {
    const systemInstruction = buildChatSystemInstruction(language);
    const prompt = buildChatPrompt(message.trim(), history);

    const result = await callGeminiWithFallback({
      contents: prompt,
      config: { systemInstruction },
    });

    res.json({ reply: result.text, modelUsed: result.modelUsed });
  } catch (error: any) {
    console.error("AI Chat Error:", error?.message || error);
    const busy = isTransientError(error);
    res.status(busy ? 503 : 500).json({
      error: busy
        ? "AI service is experiencing high demand. Please try again in a moment."
        : "Unable to generate AI response right now.",
      retryable: busy,
    });
  }
};

app.post("/api/ai/chat", handleChatRequest);
app.post("/api/gemini/chat", handleChatRequest);

// Dynamic AI Translation Endpoint for User-Posted P2P Marketplace Listings (/api/ai/translate-listing)
app.post("/api/ai/translate-listing", async (req: express.Request, res: express.Response) => {
  const { title = "", description = "", locationNotes = "", targetLang = "en" } = req.body || {};
  const cleanTitle = String(title || "").trim();
  const cleanDesc = String(description || "").trim();
  const cleanLoc = String(locationNotes || "").trim();

  if (!cleanTitle && !cleanDesc) {
    return res.json({ title: cleanTitle, description: cleanDesc, locationNotes: cleanLoc });
  }

  const normalizedLang = String(targetLang || "en").trim().toLowerCase().split(/[-_]/)[0];
  const meta = resolveLanguageMeta(normalizedLang);

  try {
    const systemInstruction = `You are a professional agricultural marketplace translator for Indian farmers.
Translate the given JSON fields accurately into ${meta.name} (${meta.nativeName}, ${meta.script} script).
Rules:
1. Return ONLY valid raw JSON with exact keys: "title", "description", "locationNotes". No markdown code fences, no extra text.
2. Preserve numbers, prices, model numbers (e.g. 575 DI, 20L, HP), and brand names naturally in ${meta.name} (${meta.script}).
3. Keep the tone natural, clear, and concise for Indian farmers.`;

    const payloadJson = JSON.stringify({
      title: cleanTitle,
      description: cleanDesc,
      locationNotes: cleanLoc,
    });

    const result = await callGeminiWithFallback({
      contents: `Translate all non-empty string values in this JSON into ${meta.name} (${meta.script}):\n${payloadJson}`,
      config: { systemInstruction },
    });

    const rawText = (result.text || "")
      .replace(/^```(?:json)?\s*/i, "")
      .replace(/```$/i, "")
      .trim();

    const jsonMatch = rawText.match(/\{[\s\S]*\}/);
    const parsed = JSON.parse(jsonMatch ? jsonMatch[0] : rawText);

    return res.json({
      title: typeof parsed?.title === "string" && parsed.title.trim() ? parsed.title.trim() : cleanTitle,
      description:
        typeof parsed?.description === "string" && parsed.description.trim()
          ? parsed.description.trim()
          : cleanDesc,
      locationNotes:
        typeof parsed?.locationNotes === "string" && parsed.locationNotes.trim()
          ? parsed.locationNotes.trim()
          : cleanLoc,
    });
  } catch (err: any) {
    console.warn("[TranslateListing] Fallback to source text:", err?.message || err);
    return res.json({
      title: cleanTitle,
      description: cleanDesc,
      locationNotes: cleanLoc,
    });
  }
});

// Direct Seller Chat Endpoint (/api/seller/chat)
const handleSellerChatRequest = async (req: express.Request, res: express.Response) => {
  const { message, item, history, language = "hi" } = req.body;
  if (!message || !item) {
    return res.status(400).json({ error: "Message and item are required" });
  }

  try {
    const isCompany = !!item.seller?.isVerifiedCompany;
    const sellerName = item.seller?.name || item.seller?.companyName || "विक्रेता";
    const sellerVillage = item.seller?.village || "खेत / डिपो";
    const itemTitle = item.title;
    const itemPrice = item.price;
    const isNegotiable = item.isNegotiable;
    const condition = item.condition || (item.isUsed ? "used" : "new");
    const yearsUsed = item.yearsUsed || "";
    const sellingReason = item.sellingReason || "";

    const systemInstruction = `You are roleplaying as the real, direct seller of an agricultural item listed on Farmkit-India.
Item Details:
- Title: "${itemTitle}"
- Listed Price: ₹${Number(itemPrice).toLocaleString("en-IN")}
- Price Negotiable: ${isNegotiable ? "Yes, slight reasonable negotiation possible on quick deal or direct farm pickup" : "No, strictly fixed fair price"}
- Condition: ${condition} ${yearsUsed ? `(${yearsUsed})` : ""}
- Seller Name: ${sellerName}
- Location: ${sellerVillage}
- Seller Profile: ${isCompany ? "Official Certified Company / Authorized Farm Machinery Dealer" : "Fellow Local Farmer selling pre-owned machinery or surplus seeds/fertilizer"}
- Details / Reason: "${sellingReason}"

${getStrictLanguageDirective(language)}

DIRECTIVES:
1. Answer the buyer's exact question directly and honestly.
2. Keep the response concise (2-4 sentences max), respectful, and friendly like a real conversation with an Indian farmer/dealer.`;

    let prompt = message;
    if (history && Array.isArray(history) && history.length > 0) {
      const formattedHistory = history
        .slice(-6)
        .map((m: any) => `${m.sender === "customer" || m.sender === "user" ? "Buyer" : "Seller"}: ${m.text}`)
        .join("\n");
      prompt = `Recent conversation:\n${formattedHistory}\n\nBuyer asks: ${message}`;
    }

    const result = await callGeminiWithFallback({
      contents: prompt,
      config: {
        systemInstruction,
      },
    });

    res.json({ reply: result.text, modelUsed: result.modelUsed });
  } catch (error: any) {
    console.warn("Seller Chat API Error, providing fallback:", error?.message || error);
    const fallbackReply = generateFallbackSellerReply(message, item, language);
    res.json({ reply: fallbackReply, fallback: true });
  }
};

app.post("/api/seller/chat", handleSellerChatRequest);

// Shared Two-Step Vision Analysis builder for AI Crop Doctor
function buildCropDoctorPayload(body: any) {
  const { imageBase64, mimeType, userNotes = "", language = "hi" } = body;
  const strictLang = getStrictLanguageDirective(language);
  const trimmedNotes = typeof userNotes === "string" ? userNotes.trim() : "";

  const systemInstruction = `You are Farmkit-India AI Crop Doctor — a fast, honest Plant Pathology Vision Specialist.
${strictLang}

TWO-STEP CHECK (STRICT):
1. HONEST OBJECT VERIFICATION FIRST: Look at what is ACTUALLY in the photo.
   - If NOT a plant/crop/leaf/fruit/vegetable/pest/soil (e.g., phone, chair, person, hand, vehicle, room, document, random object): DO NOT invent any plant disease! Honestly name what is in the photo in 1–2 sentences, answer any user question briefly, and politely ask for a clear crop/leaf photo. STOP immediately.
2. IF IT IS A PLANT/CROP/PEST/SOIL: Output crisp, concise, actionable bullets (no filler paragraphs) with EVERY heading, crop name, disease name, organic remedy, chemical/fertilizer name, and dosage unit written strictly in the active language's native script (zero English/Roman words in parentheses):
   - Identified Crop
   - Direct Answer (answer user's note, or 1-line overall health)
   - Disease / Pest Status (healthy or exact issue & severity)
   - Symptoms (1–2 brief visible clues)
   - Treatment: Organic remedy + Chemical dosage (per liter / 15-liter tank)`;

  const rawImage = String(imageBase64 || "").trim();
  const cleanBase64 = (
    rawImage.includes(",")
      ? rawImage.split(",").slice(1).join(",")
      : rawImage
  ).replace(/\s/g, "");

  if (!cleanBase64) {
    throw new Error("Invalid or empty image Base64 payload.");
  }

  const resolvedMime =
    typeof mimeType === "string" && mimeType.startsWith("image/") && mimeType !== "image/svg+xml"
      ? mimeType
      : "image/jpeg";

  const userPromptText = trimmedNotes
    ? `User note: "${trimmedNotes}". Verify what is in the photo first; if it is a crop/plant, give crisp structured diagnosis answering the note in the active language.`
    : `Verify what is in the photo first; if it is a crop/plant, give crisp structured crop health & treatment bullets in the active language.`;

  return {
    systemInstruction,
    contents: {
      parts: [
        {
          inlineData: {
            data: cleanBase64,
            mimeType: resolvedMime,
          },
        },
        {
          text: userPromptText,
        },
      ],
    },
  };
}

// Streaming SSE AI Crop Doctor Endpoint (/api/ai/diagnose/stream & /api/gemini/diagnose/stream)
const handleDiagnoseStreamRequest = async (req: express.Request, res: express.Response) => {
  const { imageBase64 } = req.body;
  if (!imageBase64) {
    return res.status(400).json({ error: "Image data is required" });
  }

  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  let aborted = false;
  res.on("close", () => {
    if (!res.writableEnded) {
      aborted = true;
    }
  });

  const sendEvent = (payload: Record<string, any>) => {
    if (aborted || res.writableEnded) return;
    res.write(`data: ${JSON.stringify(payload)}\n\n`);
    (res as any).flush?.();
  };

  try {
    const { systemInstruction, contents } = buildCropDoctorPayload(req.body);

    const result = await streamGeminiWithFallback({
      contents,
      config: { systemInstruction },
      onChunk: (chunkText) => {
        sendEvent({ chunk: chunkText });
      },
      isAborted: () => aborted,
    });

    sendEvent({ done: true, modelUsed: result.modelUsed });
    if (!res.writableEnded) res.end();
  } catch (error: any) {
    console.error("AI Diagnose Stream Error:", error?.message || error);
    sendEvent({
      error: error?.message || "AI vision service temporarily unavailable. Please retry.",
    });
    if (!res.writableEnded) res.end();
  }
};

app.post("/api/ai/diagnose/stream", handleDiagnoseStreamRequest);
app.post("/api/gemini/diagnose/stream", handleDiagnoseStreamRequest);

// Standard JSON AI Crop Doctor Endpoint (/api/ai/diagnose & /api/gemini/diagnose)
const handleDiagnoseRequest = async (req: express.Request, res: express.Response) => {
  const { imageBase64 } = req.body;
  if (!imageBase64) {
    return res.status(400).json({ error: "Image data is required" });
  }

  try {
    const { systemInstruction, contents } = buildCropDoctorPayload(req.body);

    const result = await callGeminiWithFallback({
      contents,
      config: { systemInstruction },
    });

    res.json({ report: result.text, modelUsed: result.modelUsed });
  } catch (error: any) {
    console.error("AI Diagnose Error:", error?.message || error);
    const busy = isTransientError(error);
    res.status(busy ? 503 : 500).json({
      error: busy
        ? "AI vision service is experiencing high demand. Please try again in a moment."
        : "Unable to analyze the crop photo right now.",
      retryable: busy,
    });
  }
};

app.post("/api/ai/diagnose", handleDiagnoseRequest);
app.post("/api/gemini/diagnose", handleDiagnoseRequest);

// Mandi Rates Endpoint
app.get("/api/mandi-rates", (req, res) => {
  const rates = [
    // Punjab (5 Crops)
    { id: 1, commodity: "Wheat (गेहूं)", state: "Punjab", mandi: "Khanna Mandi", price: 2325, unit: "Quintal", change: "+₹25", trend: "up" },
    { id: 2, commodity: "Basmati Paddy 1121 (बासमती धान)", state: "Punjab", mandi: "Amritsar Mandi", price: 4250, unit: "Quintal", change: "+₹80", trend: "up" },
    { id: 3, commodity: "Cotton / Narma (कपास)", state: "Punjab", mandi: "Bathinda Mandi", price: 7150, unit: "Quintal", change: "+₹45", trend: "up" },
    { id: 4, commodity: "Maize (मक्का)", state: "Punjab", mandi: "Jalandhar Mandi", price: 2180, unit: "Quintal", change: "-₹20", trend: "down" },
    { id: 5, commodity: "Mustard (सरसों)", state: "Punjab", mandi: "Ludhiana Mandi", price: 5450, unit: "Quintal", change: "+₹30", trend: "up" },

    // Haryana (5 Crops)
    { id: 6, commodity: "Wheat (गेहूं)", state: "Haryana", mandi: "Karnal Mandi", price: 2340, unit: "Quintal", change: "+₹15", trend: "up" },
    { id: 7, commodity: "Paddy / PR-126 (धान)", state: "Haryana", mandi: "Kurukshetra Mandi", price: 2210, unit: "Quintal", change: "₹0", trend: "stable" },
    { id: 8, commodity: "Mustard (सरसों)", state: "Haryana", mandi: "Hisar Mandi", price: 5620, unit: "Quintal", change: "+₹60", trend: "up" },
    { id: 9, commodity: "Bajra / Pearl Millet (बाजरा)", state: "Haryana", mandi: "Rewari Mandi", price: 2380, unit: "Quintal", change: "+₹20", trend: "up" },
    { id: 10, commodity: "Cotton / Narma (कपास)", state: "Haryana", mandi: "Sirsa Mandi", price: 7280, unit: "Quintal", change: "+₹90", trend: "up" },

    // Rajasthan (5 Crops)
    { id: 11, commodity: "Mustard (सरसों)", state: "Rajasthan", mandi: "Jaipur Mandi", price: 5650, unit: "Quintal", change: "+₹50", trend: "up" },
    { id: 12, commodity: "Bajra (बाजरा)", state: "Rajasthan", mandi: "Alwar Mandi", price: 2250, unit: "Quintal", change: "+₹15", trend: "up" },
    { id: 13, commodity: "Chana / Bengal Gram (चना)", state: "Rajasthan", mandi: "Kota Mandi", price: 5850, unit: "Quintal", change: "+₹70", trend: "up" },
    { id: 14, commodity: "Guar Seed (ग्वार)", state: "Rajasthan", mandi: "Bikaner Mandi", price: 5380, unit: "Quintal", change: "-₹40", trend: "down" },
    { id: 15, commodity: "Moong / Green Gram (मूंग)", state: "Rajasthan", mandi: "Nagaur Mandi", price: 8200, unit: "Quintal", change: "+₹110", trend: "up" },

    // Madhya Pradesh (5 Crops)
    { id: 16, commodity: "Soybean (सोयाबीन)", state: "Madhya Pradesh", mandi: "Ujjain Mandi", price: 4680, unit: "Quintal", change: "-₹30", trend: "down" },
    { id: 17, commodity: "Wheat Sharbati (शरबती गेहूं)", state: "Madhya Pradesh", mandi: "Sehore Mandi", price: 3150, unit: "Quintal", change: "+₹80", trend: "up" },
    { id: 18, commodity: "Chana (चना)", state: "Madhya Pradesh", mandi: "Vidisha Mandi", price: 5750, unit: "Quintal", change: "+₹40", trend: "up" },
    { id: 19, commodity: "Garlic (लहसुन)", state: "Madhya Pradesh", mandi: "Mandsaur Mandi", price: 14500, unit: "Quintal", change: "+₹350", trend: "up" },
    { id: 20, commodity: "Onion (प्याज़)", state: "Madhya Pradesh", mandi: "Indore Mandi", price: 1850, unit: "Quintal", change: "-₹30", trend: "down" },

    // Uttar Pradesh (5 Crops)
    { id: 21, commodity: "Wheat (गेहूं)", state: "Uttar Pradesh", mandi: "Aligarh Mandi", price: 2310, unit: "Quintal", change: "+₹10", trend: "up" },
    { id: 22, commodity: "Sugarcane (गन्ना)", state: "Uttar Pradesh", mandi: "Muzaffarnagar Mandi", price: 385, unit: "Quintal", change: "FRP Standard", trend: "stable" },
    { id: 23, commodity: "Potato (आलू)", state: "Uttar Pradesh", mandi: "Agra Mandi", price: 1450, unit: "Quintal", change: "+₹15", trend: "up" },
    { id: 24, commodity: "Paddy / Rice (धान)", state: "Uttar Pradesh", mandi: "Bareilly Mandi", price: 2190, unit: "Quintal", change: "+₹20", trend: "up" },
    { id: 25, commodity: "Mustard (सरसों)", state: "Uttar Pradesh", mandi: "Mathura Mandi", price: 5580, unit: "Quintal", change: "+₹40", trend: "up" },

    // Gujarat (5 Crops)
    { id: 26, commodity: "Cotton / Kapas (कपास)", state: "Gujarat", mandi: "Rajkot Mandi", price: 7350, unit: "Quintal", change: "+₹120", trend: "up" },
    { id: 27, commodity: "Groundnut / Peanut (मूंगफली)", state: "Gujarat", mandi: "Junagadh Mandi", price: 6420, unit: "Quintal", change: "+₹65", trend: "up" },
    { id: 28, commodity: "Castor / Arandi (अरंडी)", state: "Gujarat", mandi: "Mehsana Mandi", price: 6100, unit: "Quintal", change: "-₹25", trend: "down" },
    { id: 29, commodity: "Cumin / Jeera (जीरा)", state: "Gujarat", mandi: "Unjha Mandi", price: 26500, unit: "Quintal", change: "+₹450", trend: "up" },
    { id: 30, commodity: "Wheat (गेहूं)", state: "Gujarat", mandi: "Gondal Mandi", price: 2420, unit: "Quintal", change: "+₹30", trend: "up" },

    // Maharashtra (5 Crops)
    { id: 31, commodity: "Onion (प्याज़)", state: "Maharashtra", mandi: "Lasalgaon Mandi", price: 2100, unit: "Quintal", change: "-₹50", trend: "down" },
    { id: 32, commodity: "Soybean (सोयाबीन)", state: "Maharashtra", mandi: "Latur Mandi", price: 4720, unit: "Quintal", change: "+₹35", trend: "up" },
    { id: 33, commodity: "Cotton (कपास)", state: "Maharashtra", mandi: "Akola Mandi", price: 7290, unit: "Quintal", change: "+₹70", trend: "up" },
    { id: 34, commodity: "Tur / Pigeon Pea (अरहर/तुअर)", state: "Maharashtra", mandi: "Solapur Mandi", price: 9400, unit: "Quintal", change: "+₹150", trend: "up" },
    { id: 35, commodity: "Pomegranate / Anar (अनार)", state: "Maharashtra", mandi: "Nashik Mandi", price: 11200, unit: "Quintal", change: "+₹200", trend: "up" },
  ];
  res.json({ lastUpdated: new Date().toLocaleDateString("hi-IN"), data: rates });
});

// Government Schemes Endpoint
app.get("/api/schemes", (req, res) => {
  const schemes = [
    {
      id: "pm-kisan",
      title: "PM-Kisan Samman Nidhi Yojana",
      titleHi: "प्रधानमंत्री किसान सम्मान निधि योजना",
      benefit: "₹6,000 per year in 3 equal installments directly to bank accounts.",
      benefitHi: "प्रति वर्ष ₹6,000 की वित्तीय सहायता (3 किस्तों में सीधे खाते में)।",
      eligibility: "All small and marginal landholding farmer families.",
      linkText: "Apply / Check Status on PM Kisan Portal",
      icon: "ShieldCheck",
    },
    {
      id: "kcc",
      title: "Kisan Credit Card (KCC) Scheme",
      titleHi: "किसान क्रेडिट कार्ड (KCC)",
      benefit: "Concessional loans up to ₹3 Lakh at effectively 4% interest rate on timely repayment.",
      benefitHi: "समय पर भुगतान करने पर मात्र 4% ब्याज दर पर ₹3 लाख तक का सस्ता कृषि ऋण।",
      eligibility: "Farmers, tenant farmers, sharecroppers, self-help groups.",
      linkText: "Download KCC Form",
      icon: "CreditCard",
    },
    {
      id: "pmksy",
      title: "PM Krishi Sinchayee Yojana / Solar Pump (PM-KUSUM)",
      titleHi: "पीएम कुसुम सोलर पंप योजना (PM-KUSUM)",
      benefit: "Up to 60% subsidy on installing standalone solar agriculture pumps.",
      benefitHi: "सोलर पंप लगवाने पर सरकार की तरफ से 60% तक की भारी सब्सिडी।",
      eligibility: "Individual farmers, water user associations, cooperatives.",
      linkText: "Apply Solar Pump Subsidy",
      icon: "Sun",
    },
    {
      id: "pmfby",
      title: "PM Fasal Bima Yojana (Crop Insurance)",
      titleHi: "प्रधानमंत्री फसल बीमा योजना (PMFBY)",
      benefit: "Comprehensive crop loss coverage against non-preventable natural risks.",
      benefitHi: "प्राकृतिक आपदा, सूखा या बाढ से फसल नुकसान पर 100% तक बीमा सुरक्षा।",
      eligibility: "All farmers growing notified crops in notified areas.",
      linkText: "Calculate Premium / Register Claim",
      icon: "Umbrella",
    },
  ];
  res.json({ data: schemes });
});

// Serve static assets from public folder
app.use(express.static(path.join(process.cwd(), "public")));

// Start Server & Vite Setup
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`🌾 Farmkit-India App running on http://localhost:${PORT}`);
  });
}

startServer();
