import "@testing-library/jest-dom/vitest";
import { afterEach } from "vitest";
import { cleanup, configure } from "@testing-library/react";

// findBy*/waitFor default to 1 s. Under CPU load (e.g. the backend test-suite running at the same time) a correct render can take longer than that, which made one test fail intermittently.
// Only the time allowed to wait changes: every assertion is exactly as written.
configure({ asyncUtilTimeout: 5000 });

afterEach(() => {
  cleanup();
  sessionStorage.clear();
});
