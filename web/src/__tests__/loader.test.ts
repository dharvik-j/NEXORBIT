/**
 * Phase 7 — the data adapter and its fallback.
 *
 * The rule these tests exist to protect: A LIVE SOURCE IS NEVER A DEPENDENCY.
 * Phase 6 fixed the frozen local bundle as the contract and Phase 7 keeps it, so
 * every way a remote prefix can fail must end with the local bundle loaded and
 * the reason reported — not with a blank screen, and not with a silent switch
 * the operator cannot see.
 *
 * `fetch` is stubbed rather than a server started: the point under test is the
 * adapter's decision logic, and a real socket would make these tests depend on
 * the very reachability they are meant to make irrelevant. The bytes served to
 * the "local" path are the REAL bundle from disk, so a schema drift in the
 * Python exporter still fails here.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const DATA = resolve(__dirname, "../../public/data");
const JSON_FILES = [
  "manifest.json",
  "objects.json",
  "trajectories.json",
  "events.json",
  "mitigation.json",
  "timeline.json",
];
const BIN_FILES = ["states.f32", "fragments.f32"];

function localBody(name: string): BodyInit {
  const buf = readFileSync(resolve(DATA, name));
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

/** A fetch that serves the real bundle for any URL matching `prefix`. */
function serveBundle(prefix: string) {
  return async (url: string): Promise<Response> => {
    const name = url.split("/").pop()!;
    if (!url.startsWith(prefix)) throw new TypeError("fetch failed");
    if (![...JSON_FILES, ...BIN_FILES].includes(name)) {
      return new Response(null, { status: 404 });
    }
    return new Response(localBody(name), { status: 200 });
  };
}

const REMOTE = "https://noack.example/data";

async function freshLoader() {
  vi.resetModules();
  return await import("../data/loader");
}

let calls: string[] = [];

beforeEach(() => {
  calls = [];
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.resetModules();
});

function stubFetch(handler: (url: string) => Promise<Response>) {
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    const url = String(input);
    calls.push(url);
    return handler(url);
  });
}

describe("scenario adapter — no live source configured", () => {
  it("loads the local bundle and reports no fallback", async () => {
    vi.stubEnv("VITE_NOACK_API", "");
    stubFetch(serveBundle("/data"));
    const { loadScenarioWithSource } = await freshLoader();

    const res = await loadScenarioWithSource();
    expect(res.source).toBe("local");
    expect(res.fallbackReason).toBeNull();
    expect(res.bundle.objects.length).toBe(res.bundle.manifest.objectCount);
    expect(calls.every((u) => u.startsWith("/data"))).toBe(true);
  });

  it("fetches every document the schema declares, including both binaries", async () => {
    vi.stubEnv("VITE_NOACK_API", "");
    stubFetch(serveBundle("/data"));
    const { loadScenarioWithSource } = await freshLoader();

    await loadScenarioWithSource();
    for (const f of [...JSON_FILES, ...BIN_FILES]) {
      expect(calls.some((u) => u.endsWith(f))).toBe(true);
    }
  });
});

describe("scenario adapter — a live source is configured", () => {
  it("prefers the live source when it works", async () => {
    vi.stubEnv("VITE_NOACK_API", REMOTE);
    stubFetch(serveBundle(REMOTE));
    const { loadScenarioWithSource } = await freshLoader();

    const res = await loadScenarioWithSource();
    expect(res.source).toBe("remote");
    expect(res.fallbackReason).toBeNull();
    expect(calls.some((u) => u.startsWith(REMOTE))).toBe(true);
  });

  it("tolerates a trailing slash on the configured prefix", async () => {
    vi.stubEnv("VITE_NOACK_API", `${REMOTE}///`);
    stubFetch(serveBundle(REMOTE));
    const { loadScenarioWithSource } = await freshLoader();

    const res = await loadScenarioWithSource();
    expect(res.source).toBe("remote");
    expect(calls.some((u) => u.includes("//data/manifest.json"))).toBe(false);
  });
});

describe("scenario adapter — every way the live source can fail", () => {
  const cases: [string, (url: string) => Promise<Response>][] = [
    [
      "connection refused",
      async (url) => {
        if (url.startsWith(REMOTE)) throw new TypeError("fetch failed");
        return serveBundle("/data")(url);
      },
    ],
    [
      "HTTP 500",
      async (url) => {
        if (url.startsWith(REMOTE)) return new Response(null, { status: 500 });
        return serveBundle("/data")(url);
      },
    ],
    [
      "HTTP 404 on one document only",
      async (url) => {
        if (url === `${REMOTE}/mitigation.json`)
          return new Response(null, { status: 404 });
        if (url.startsWith(REMOTE)) return serveBundle(REMOTE)(url);
        return serveBundle("/data")(url);
      },
    ],
    [
      "valid JSON of the wrong shape",
      async (url) => {
        if (url === `${REMOTE}/manifest.json`)
          return new Response(JSON.stringify({ objectCount: 3, epochCount: 3 }), {
            status: 200,
          });
        if (url.startsWith(REMOTE)) return serveBundle(REMOTE)(url);
        return serveBundle("/data")(url);
      },
    ],
    [
      "a truncated state buffer",
      async (url) => {
        if (url === `${REMOTE}/states.f32`)
          return new Response(new Float32Array(9).buffer, { status: 200 });
        if (url.startsWith(REMOTE)) return serveBundle(REMOTE)(url);
        return serveBundle("/data")(url);
      },
    ],
    [
      "a truncated fragment buffer",
      async (url) => {
        if (url === `${REMOTE}/fragments.f32`)
          return new Response(new Float32Array(9).buffer, { status: 200 });
        if (url.startsWith(REMOTE)) return serveBundle(REMOTE)(url);
        return serveBundle("/data")(url);
      },
    ],
  ];

  for (const [label, handler] of cases) {
    it(`falls back to the local bundle on ${label}, and says why`, async () => {
      vi.stubEnv("VITE_NOACK_API", REMOTE);
      stubFetch(handler);
      const { loadScenarioWithSource } = await freshLoader();

      const res = await loadScenarioWithSource();
      expect(res.source).toBe("local");
      // The reason must be non-empty. A silent fallback is a lie: the operator
      // would believe they were looking at live data.
      expect(res.fallbackReason).toBeTruthy();
      expect(res.fallbackReason!.length).toBeGreaterThan(0);
      // And the bundle that loaded must be complete, not partial.
      expect(res.bundle.objects.length).toBe(res.bundle.manifest.objectCount);
      expect(res.bundle.states.length).toBe(
        res.bundle.manifest.objectCount * res.bundle.manifest.epochCount * 3,
      );
    });
  }

  it("gives up on a live source that never answers, rather than hanging forever", async () => {
    vi.stubEnv("VITE_NOACK_API", REMOTE);
    vi.stubEnv("VITE_NOACK_API_TIMEOUT_MS", "40");
    stubFetch(async (url) => {
      if (url.startsWith(REMOTE)) {
        // Honour the abort signal the adapter attaches; a demo must not stall
        // behind a source that accepted the connection and then went quiet.
        return await new Promise<Response>((_resolve, reject) => {
          const t = setTimeout(() => reject(new Error("never")), 10_000);
          const stop = () => {
            clearTimeout(t);
            reject(new DOMException("aborted", "AbortError"));
          };
          setTimeout(stop, 60);
        });
      }
      return serveBundle("/data")(url);
    });
    const { loadScenarioWithSource } = await freshLoader();

    const t0 = Date.now();
    const res = await loadScenarioWithSource();
    expect(Date.now() - t0).toBeLessThan(3000);
    expect(res.source).toBe("local");
    expect(res.fallbackReason).toBeTruthy();
  });

  it("the local bundle failing is the only unrecoverable case", async () => {
    vi.stubEnv("VITE_NOACK_API", "");
    stubFetch(async () => new Response(null, { status: 404 }));
    const { loadScenarioWithSource } = await freshLoader();

    await expect(loadScenarioWithSource()).rejects.toThrow(/failed to load/);
  });
});
