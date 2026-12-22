import { beforeEach, describe, expect, it, vi } from "vitest";
import { CONFIDENCE_THRESHOLD, HISTORY_LIMIT, isUploadConfigured, MODEL_INPUT_SIZE } from "../config";

// Allow Node/Vitest to resolve Metro's `require("...tflite")` asset calls.
const req = require as unknown as { extensions?: Record<string, (m: { exports: unknown }) => void> };
if (req.extensions) {
  req.extensions[".tflite"] = (m) => {
    m.exports = 1;
  };
}

// ---- Shared mock state ----
const mockRunSync = vi.fn();
const mockLoadTensorflowModel = vi.fn();
const mockDownloadAsync = vi.fn();
const mockManipulateAsync = vi.fn();
const mockGetSize = vi.fn();
const mockJpegDecode = vi.fn();
const mockDeleteAsync = vi.fn();

// In-memory SQLite mock backing db.ts tests
const sqliteState = {
  results: [] as {
    id: number;
    created_at: string;
    photo_path: string;
    verdict: string;
    adulterant: string | null;
    confidence: number;
    est_pct: number | null;
    food_type: string;
  }[],
  uploadQueue: [] as { result_id: number; status: string; created_at: string }[],
  kv: new Map<string, string>(),
  nextId: 1,
  lastLimit: undefined as number | undefined,
};

vi.mock("../../assets/models/tirat_model.tflite", () => ({ default: 1 }));
vi.mock("../../assets/models/redchili_model.tflite", () => ({ default: 2 }));

vi.mock("react-native", () => ({
  Image: {
    getSize: (...args: unknown[]) => mockGetSize(...args),
  },
}));

vi.mock("expo-image-manipulator", () => ({
  SaveFormat: { JPEG: "jpeg", PNG: "png" },
  manipulateAsync: (...args: unknown[]) => mockManipulateAsync(...args),
}));

vi.mock("jpeg-js", () => ({
  default: {
    decode: (...args: unknown[]) => mockJpegDecode(...args),
  },
  decode: (...args: unknown[]) => mockJpegDecode(...args),
}));

vi.mock("react-native-fast-tflite", () => ({
  loadTensorflowModel: (...args: unknown[]) => mockLoadTensorflowModel(...args),
}));

vi.mock("expo-asset", () => ({
  Asset: {
    fromModule: () => ({
      uri: "file:///mock/model.tflite",
      localUri: "file:///mock/model.tflite",
      downloadAsync: mockDownloadAsync,
    }),
  },
}));

vi.mock("expo-file-system/legacy", () => ({
  cacheDirectory: "file:///mock/cache/",
  documentDirectory: "file:///mock/docs/",
  EncodingType: { Base64: "base64" },
  makeDirectoryAsync: vi.fn().mockResolvedValue(undefined),
  copyAsync: vi.fn().mockResolvedValue(undefined),
  readAsStringAsync: vi.fn().mockResolvedValue(""),
  writeAsStringAsync: vi.fn().mockResolvedValue(undefined),
  deleteAsync: (...args: unknown[]) => mockDeleteAsync(...args),
}));

vi.mock("expo-sqlite", () => ({
  openDatabaseSync: () => ({
    execSync: vi.fn(),
    getAllSync: (sql: string, params: unknown[] = []) => {
      if (sql.includes("PRAGMA table_info")) return [{ name: "food_type" }];
      if (sql.includes("FROM results r")) {
        sqliteState.lastLimit = params[0] as number;
        return [...sqliteState.results]
          .sort((a, b) => b.id - a.id)
          .slice(0, sqliteState.lastLimit)
          .map((r) => {
            const q = sqliteState.uploadQueue.find((u) => u.result_id === r.id);
            return { ...r, queued: q?.status === "pending" ? 1 : 0 };
          });
      }
      if (sql.includes("WHERE id NOT IN")) return [];
      if (sql.includes("FROM upload_queue q")) {
        return sqliteState.uploadQueue
          .filter((q) => q.status === "pending")
          .map((q) => {
            const r = sqliteState.results.find((res) => res.id === q.result_id);
            return { result_id: q.result_id, photo_path: r?.photo_path ?? "" };
          });
      }
      return [];
    },
    getFirstSync: (sql: string, params: unknown[] = []) => {
      if (sql.includes("SELECT value FROM kv")) {
        const val = sqliteState.kv.get(String(params[0]));
        return val !== undefined ? { value: val } : null;
      }
      if (sql.includes("SELECT photo_path FROM results")) {
        const r = sqliteState.results.find((row) => row.id === params[0]);
        return r ? { photo_path: r.photo_path } : null;
      }
      if (sql.includes("COUNT(*) AS n FROM upload_queue")) {
        return { n: sqliteState.uploadQueue.filter((q) => q.status === "pending").length };
      }
      return null;
    },
    runSync: (sql: string, params: unknown[] = []) => {
      if (sql.startsWith("INSERT INTO results")) {
        const id = sqliteState.nextId++;
        sqliteState.results.push({
          id,
          created_at: String(params[0]),
          photo_path: String(params[1]),
          verdict: String(params[2]),
          adulterant: params[3] ? String(params[3]) : null,
          confidence: Number(params[4]),
          est_pct: params[5] !== null ? Number(params[5]) : null,
          food_type: String(params[6]),
        });
        return { lastInsertRowId: id };
      }
      if (sql.startsWith("DELETE FROM upload_queue WHERE result_id")) {
        sqliteState.uploadQueue = sqliteState.uploadQueue.filter((q) => q.result_id !== params[0]);
      } else if (sql.startsWith("DELETE FROM results WHERE id")) {
        sqliteState.results = sqliteState.results.filter((r) => r.id !== params[0]);
      } else if (sql.startsWith("INSERT OR IGNORE INTO upload_queue")) {
        const id = Number(params[0]);
        if (!sqliteState.uploadQueue.some((q) => q.result_id === id)) {
          sqliteState.uploadQueue.push({ result_id: id, status: "pending", created_at: String(params[1]) });
        }
      } else if (sql.startsWith("UPDATE upload_queue SET status = 'uploaded'")) {
        const row = sqliteState.uploadQueue.find((q) => q.result_id === params[0]);
        if (row) row.status = "uploaded";
      } else if (sql.startsWith("INSERT INTO kv")) {
        sqliteState.kv.set(String(params[0]), String(params[1]));
      }
      return { lastInsertRowId: 0 };
    },
  }),
}));

function makeRgbaFrame(pixelFn: (x: number, y: number) => [number, number, number]): Uint8Array {
  const data = new Uint8Array(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 4);
  for (let y = 0; y < MODEL_INPUT_SIZE; y++) {
    for (let x = 0; x < MODEL_INPUT_SIZE; x++) {
      const idx = (y * MODEL_INPUT_SIZE + x) * 4;
      const [r, g, b] = pixelFn(x, y);
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }
  return data;
}

describe("preprocess.ts (imageToModelInput)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetSize.mockImplementation((_uri: string, ok: (w: number, h: number) => void) => ok(400, 300));
    mockManipulateAsync.mockResolvedValue({
      uri: "file:///mock/cropped.jpg",
      width: MODEL_INPUT_SIZE,
      height: MODEL_INPUT_SIZE,
      base64: "AAAA",
    });
  });

  it("computes luma sharpness across green/blue channels, not only red", async () => {
    const { imageToModelInput } = await import("../ml/preprocess");
    // Green-only checkerboard with R=0: red-channel sharpness would be 0,
    // full luma sharpness must be > 0.
    const rgba = makeRgbaFrame((x, y) => [0, (x + y) % 2 === 0 ? 200 : 20, 0]);
    mockJpegDecode.mockReturnValue({ width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE, data: rgba });

    const res = await imageToModelInput("file:///mock/photo.jpg");
    expect(res.input.length).toBe(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3);
    expect(res.sharpnessScore).toBeGreaterThan(50);
    expect(res.textureVariance).toBeGreaterThan(150);
  });

  it("recovers when EXIF rotation swaps dimensions relative to Image.getSize", async () => {
    const { imageToModelInput } = await import("../ml/preprocess");
    mockGetSize.mockImplementation((_uri: string, ok: (w: number, h: number) => void) => ok(300, 400));
    mockManipulateAsync
      .mockResolvedValueOnce({ uri: "file:///mock/r1.jpg", width: 224, height: 168 }) // swapped!
      .mockResolvedValueOnce({ uri: "file:///mock/r2.jpg", width: 299, height: 224 }) // fallback
      .mockResolvedValueOnce({ uri: "file:///mock/crop.jpg", width: 224, height: 224, base64: "AAAA" });

    const rgba = makeRgbaFrame(() => [200, 50, 50]);
    mockJpegDecode.mockReturnValue({ width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE, data: rgba });

    await imageToModelInput("file:///mock/exif.jpg");
    expect(mockManipulateAsync).toHaveBeenCalledTimes(3);
  });
});

describe("inference.ts (analyzePhoto & preloadModels)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockDownloadAsync.mockResolvedValue(undefined);
    mockLoadTensorflowModel.mockResolvedValue({ runSync: mockRunSync });
    mockGetSize.mockImplementation((_uri: string, ok: (w: number, h: number) => void) => ok(400, 400));
    mockManipulateAsync.mockResolvedValue({
      uri: "file:///mock/crop.jpg",
      width: MODEL_INPUT_SIZE,
      height: MODEL_INPUT_SIZE,
      base64: "AAAA",
    });
  });

  it("returns model_error when model loading fails", async () => {
    vi.resetModules();
    mockLoadTensorflowModel.mockRejectedValue(new Error("boom"));
    const { analyzePhoto } = await import("../ml/inference");

    const res = await analyzePhoto("file:///mock/chili.jpg", "redchili");
    expect(res.status).toBe("model_error");
  });

  it("rejects uniform surfaces BEFORE running model.runSync", async () => {
    vi.resetModules();
    const { analyzePhoto } = await import("../ml/inference");
    const rgba = makeRgbaFrame(() => [180, 40, 40]); // zero variance
    mockJpegDecode.mockReturnValue({ width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE, data: rgba });

    const res = await analyzePhoto("file:///mock/wall.jpg", "redchili");
    expect(res).toMatchObject({ status: "not_food", reason: "texture" });
    expect(mockRunSync).not.toHaveBeenCalled();
  });

  it("rejects blurry photos BEFORE running model.runSync", async () => {
    vi.resetModules();
    const { analyzePhoto } = await import("../ml/inference");
    // Smooth horizontal gradient: high variance, very low adjacent gradient
    const rgba = makeRgbaFrame((x) => [Math.min(255, Math.floor(x * 0.5) + 100), 30, 30]);
    mockJpegDecode.mockReturnValue({ width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE, data: rgba });

    const res = await analyzePhoto("file:///mock/blur.jpg", "redchili");
    expect(res.status).toBe("blurry");
    expect(mockRunSync).not.toHaveBeenCalled();
  });

  it("enforces CONFIDENCE_THRESHOLD for redchili inside analyzePhoto", async () => {
    vi.resetModules();
    const { analyzePhoto } = await import("../ml/inference");
    const rgba = makeRgbaFrame((x, y) => ((x + y) % 2 === 0 ? [210, 40, 40] : [160, 30, 30]));
    mockJpegDecode.mockReturnValue({ width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE, data: rgba });

    mockRunSync.mockReturnValueOnce([new Float32Array([0.6, 0.4]).buffer]);
    const low = await analyzePhoto("file:///mock/chili.jpg", "redchili");
    expect(low).toMatchObject({ status: "ok", verdict: "inconclusive", confidence: expect.closeTo(0.6, 5) });
    expect(CONFIDENCE_THRESHOLD).toBe(0.7);

    mockRunSync.mockReturnValueOnce([new Float32Array([0.1, 0.9]).buffer]);
    const high = await analyzePhoto("file:///mock/chili.jpg", "redchili");
    expect(high).toMatchObject({ status: "ok", verdict: "adulterated", estPct: null });
  });

  it("preloadModels skips dummy teff model", async () => {
    vi.resetModules();
    const { preloadModels } = await import("../ml/inference");
    await preloadModels();
    expect(mockLoadTensorflowModel).toHaveBeenCalledTimes(1);
  });
});

describe("db.ts & uploader.ts", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sqliteState.results = [];
    sqliteState.uploadQueue = [];
    sqliteState.kv.clear();
    sqliteState.nextId = 1;
    sqliteState.lastLimit = undefined;
  });

  it("defaults getHistory to HISTORY_LIMIT, tracks queued status accurately, and deletes scans", async () => {
    const dbMod = await import("../db/db");
    dbMod.setKV("opt_in", "1");
    const id = dbMod.saveResult({
      photoPath: "file:///mock/docs/photos/1.jpg",
      verdict: "pure",
      adulterant: null,
      confidence: 0.95,
      estPct: null,
      foodType: "redchili",
    });
    dbMod.enqueueForUpload(id);

    let rows = dbMod.getHistory();
    expect(sqliteState.lastLimit).toBe(HISTORY_LIMIT);
    expect(rows[0].queued).toBe(1);

    dbMod.markUploaded(id);
    rows = dbMod.getHistory();
    expect(rows[0].queued).toBe(0);

    await dbMod.deleteScanById(id);
    expect(mockDeleteAsync).toHaveBeenCalledWith("file:///mock/docs/photos/1.jpg", { idempotent: true });
    expect(dbMod.getHistory()).toHaveLength(0);
  });

  it("flushQueue returns configured:false when EXPO_PUBLIC_UPLOAD_URL is unset", async () => {
    const { flushQueue } = await import("../upload/uploader");
    expect(isUploadConfigured()).toBe(false);
    const res = await flushQueue();
    expect(res).toEqual({
      uploaded: 0,
      failed: 0,
      configured: false,
      note: "Upload endpoint not configured",
    });
  });
});
