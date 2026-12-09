import assert from "node:assert/strict";
import test from "node:test";

import { createLearnApi } from "../../smartrain/learn_ui/api.js";

test("Learn API distinguishes an expired token from Host and Origin failures", async (context) => {
  const originalFetch = globalThis.fetch;
  context.after(() => { globalThis.fetch = originalFetch; });
  const events = { failures: 0, restarts: 0, successes: 0 };
  const { request } = createLearnApi({
    token: "test-token",
    onFailure: () => { events.failures += 1; },
    onRestarted: () => { events.restarts += 1; },
    onSuccess: () => { events.successes += 1; },
  });
  const forbidden = (code) => ({
    ok: false,
    status: 403,
    json: async () => ({ code, error: code }),
  });

  globalThis.fetch = async () => forbidden("host_forbidden");
  await assert.rejects(request("/api/jobs/compare"), (error) => error.code === "host_forbidden");
  assert.equal(events.restarts, 0);

  globalThis.fetch = async () => forbidden("origin_forbidden");
  await assert.rejects(request("/api/jobs/compare"), (error) => error.code === "origin_forbidden");
  assert.equal(events.restarts, 0);

  globalThis.fetch = async () => forbidden("token_invalid");
  await assert.rejects(request("/api/jobs/compare"), (error) => error.code === "token_invalid");
  assert.equal(events.restarts, 1);

  globalThis.fetch = async () => { throw new Error("offline"); };
  await assert.rejects(request("/api/status"), (error) => error.offline === true);
  assert.equal(events.failures, 1);
  assert.equal(events.successes, 2);
});
