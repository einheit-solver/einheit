/**
 * `<base>/symbols.json` — the index the search box fetches.
 *
 * Small on purpose: a path, a kind, where it lives, one line of prose. It is
 * the only JSON of this reference a browser ever sees; the rustdoc dumps stay
 * on disk. Typed as the search element's own entry type, so producer and
 * consumer cannot drift.
 */

import type { APIRoute } from "astro";
import { base, root, symbols } from "virtual:starlight-rustdoc";

export const prerender = true;

export const GET: APIRoute = () =>
	new Response(
		JSON.stringify({
			crate: root,
			base,
			generated: new Date().toISOString(),
			symbols,
		}),
		{ headers: { "content-type": "application/json; charset=utf-8" } },
	);
