/**
 * `<base>/llms.txt` — the whole Rust API surface as plain markdown.
 *
 * One URL that hands a model the entire reference. See `markdown.ts` for why
 * this is rendered here rather than by `starlight-llms-txt`.
 */

import type { APIRoute } from "astro";
import { base, llms, root } from "virtual:starlight-rustdoc";

export const prerender = true;

export const GET: APIRoute = ({ site, url }) => {
	const origin = site === undefined ? url.origin : site.href.replace(/\/$/, "");
	const header = [
		`# ${root} — Rust API reference`,
		"",
		`> The public API of the \`${root}\` crates, generated from rustdoc JSON.`,
		`> Rendered pages: ${origin}/${base}/`,
		"",
	].join("\n");
	return new Response(`${header}\n${llms}`, {
		headers: { "content-type": "text/markdown; charset=utf-8" },
	});
};
