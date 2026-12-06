import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import express from "express";
import { createServer as createViteServer } from "vite";

const PORT = 3000;
const ROOT_DIR = process.cwd();
const UPLOADS_DIR = path.resolve(ROOT_DIR, "datasets", "uploads");
const ALLOWED_ACTIONS = new Set([
  "summary",
  "train",
  "analyze",
  "state",
  "benchmarks",
  "replay",
  "explain",
  "ack_alert",
]);

fs.mkdirSync(UPLOADS_DIR, { recursive: true });

function runPythonEngine(action: string, payload: Record<string, unknown> = {}): Promise<unknown> {
  if (!ALLOWED_ACTIONS.has(action)) {
    return Promise.reject(new Error("Unsupported engine action"));
  }

  return new Promise((resolve, reject) => {
    const child = spawn(
      "python3",
      ["-m", "src.engine_cli", action, "--payload", JSON.stringify(payload)],
      {
        cwd: ROOT_DIR,
        shell: false,
      }
    );

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (chunk: Buffer) => {
      stdout += chunk.toString("utf8");
    });

    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString("utf8");
    });

    child.on("error", (err) => {
      reject(err);
    });

    child.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(stderr.trim() || `Python engine exited with code ${code}`));
        return;
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (err) {
        reject(new Error(`Failed to parse Python engine response: ${String(err)}`));
      }
    });
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "20mb" }));

  app.get("/api/health", (_req, res) => {
    const bundleExists = fs.existsSync(
      path.resolve(ROOT_DIR, "models", "ev_can_sentinel_bundle.json")
    );
    res.json({
      status: "ok",
      service: "EV-CAN Sentinel",
      model_bundle_present: bundleExists,
      passive_ids_only: true,
    });
  });

  app.get("/api/dataset/summary", async (_req, res) => {
    try {
      const data = await runPythonEngine("summary");
      res.json(data);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/dataset/upload", async (req, res) => {
    try {
      const { filename, content } = req.body as { filename?: unknown; content?: unknown };
      if (typeof filename !== "string" || typeof content !== "string") {
        res.status(400).json({ error: "Expected string 'filename' and 'content'." });
        return;
      }
      if (Buffer.byteLength(content, "utf8") > 20 * 1024 * 1024) {
        res.status(413).json({ error: "Uploaded file exceeds 20 MB limit." });
        return;
      }

      const rawBase = path.basename(filename);
      const safeName = rawBase.replace(/[^a-zA-Z0-9._-]/g, "_");
      const ext = path.extname(safeName).toLowerCase();
      if (ext !== ".csv" && ext !== ".txt") {
        res.status(400).json({ error: "Only .csv and .txt CAN capture files are permitted." });
        return;
      }

      const targetPath = path.resolve(UPLOADS_DIR, safeName);
      if (!targetPath.startsWith(UPLOADS_DIR + path.sep)) {
        res.status(400).json({ error: "Invalid destination filename." });
        return;
      }

      await fs.promises.writeFile(targetPath, content, "utf8");
      const summary = await runPythonEngine("summary");
      res.json({ uploaded_file: safeName, summary });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/dataset/clear-uploads", async (_req, res) => {
    try {
      const entries = await fs.promises.readdir(UPLOADS_DIR);
      await Promise.all(
        entries.map((entry) => {
          const target = path.resolve(UPLOADS_DIR, entry);
          if (target.startsWith(UPLOADS_DIR + path.sep)) {
            return fs.promises.unlink(target);
          }
          return Promise.resolve();
        })
      );
      const summary = await runPythonEngine("summary");
      res.json({ cleared: true, summary });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/models/train", async (req, res) => {
    try {
      const payload = typeof req.body === "object" && req.body !== null ? req.body : {};
      const result = await runPythonEngine("train", payload as Record<string, unknown>);
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/detection/analyze", async (req, res) => {
    try {
      const payload = typeof req.body === "object" && req.body !== null ? req.body : {};
      const state = await runPythonEngine("analyze", payload as Record<string, unknown>);
      res.json(state);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/detection/replay", async (req, res) => {
    try {
      const payload = typeof req.body === "object" && req.body !== null ? req.body : {};
      const replay = await runPythonEngine("replay", payload as Record<string, unknown>);
      res.json(replay);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/detection/results", async (req, res) => {
    try {
      const state = (await runPythonEngine("state")) as {
        data_origin?: string;
        is_synthetic?: boolean;
        window_size?: number;
        updated_at_utc?: string;
        summary?: Record<string, unknown>;
        results?: Array<Record<string, unknown>>;
        alerts?: Array<Record<string, unknown>>;
        explanations?: Record<string, unknown>;
      };
      const outcomeFilter = typeof req.query.outcome === "string" ? req.query.outcome : "All";
      let results = state.results || [];
      if (outcomeFilter && outcomeFilter !== "All") {
        results = results.filter(
          (r) => String(r.outcome).toLowerCase() === outcomeFilter.toLowerCase()
        );
      }
      res.json({
        data_origin: state.data_origin,
        is_synthetic: state.is_synthetic,
        window_size: state.window_size,
        updated_at_utc: state.updated_at_utc,
        summary: state.summary,
        results,
        alerts: state.alerts || [],
        explanations: state.explanations || {},
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/alerts", async (req, res) => {
    try {
      const state = (await runPythonEngine("state")) as {
        alerts?: Array<Record<string, unknown>>;
      };
      let alerts = state.alerts || [];
      const severity = typeof req.query.severity === "string" ? req.query.severity : "All";
      const category = typeof req.query.attack_category === "string" ? req.query.attack_category : "All";

      if (severity && severity !== "All") {
        alerts = alerts.filter(
          (a) => String(a.severity).toLowerCase() === severity.toLowerCase()
        );
      }
      if (category && category !== "All") {
        alerts = alerts.filter(
          (a) => String(a.attack_category).toLowerCase() === category.toLowerCase()
        );
      }
      res.json({ count: alerts.length, alerts });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post("/api/alerts/:id/ack", async (req, res) => {
    try {
      const alertId = req.params.id;
      const out = await runPythonEngine("ack_alert", { alert_id: alertId });
      res.json(out);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/models/metrics", async (_req, res) => {
    try {
      const bench = await runPythonEngine("benchmarks");
      res.json(bench);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/models/comparison", async (_req, res) => {
    try {
      const bench = (await runPythonEngine("benchmarks")) as Record<string, unknown>;
      res.json(bench);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get("/api/explainability/:id", async (req, res) => {
    try {
      const exp = await runPythonEngine("explain", { id: req.params.id });
      res.json(exp);
    } catch (err) {
      res.status(404).json({ error: (err as Error).message });
    }
  });

  if (process.env.NODE_ENV === "production") {
    const distDir = path.resolve(ROOT_DIR, "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.resolve(distDir, "index.html"));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`EV-CAN Sentinel server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start EV-CAN Sentinel server:", err);
  process.exit(1);
});
