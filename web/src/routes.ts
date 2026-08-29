import { useEffect, useState } from "react";

/**
 * Two-route hash router.
 *
 * A router library would be four dependencies and a build-size hit to answer
 * one question — Engineering Mode or Mission Demo. Hash routing also means the
 * built app works from a plain static file server or a `file://` open, with no
 * server-side rewrite rules, which matters for a demo that has to run on
 * someone else's laptop.
 */
export type Route = "engineering" | "demo";

export const ROUTES: Record<Route, string> = {
  engineering: "#/",
  demo: "#/demo",
};

export function routeFromHash(hash: string): Route {
  return hash.replace(/^#/, "").replace(/\/+$/, "") === "/demo"
    ? "demo"
    : "engineering";
}

export function useRoute(): [Route, (r: Route) => void] {
  const [route, setRoute] = useState<Route>(() =>
    routeFromHash(typeof window === "undefined" ? "" : window.location.hash),
  );

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = (r: Route) => {
    window.location.hash = ROUTES[r];
    setRoute(r);
  };

  return [route, go];
}
