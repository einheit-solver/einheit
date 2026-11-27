/**
 * The reference's own smoke test.
 *
 * rustdoc's JSON is unstable and versioned, and every failure mode this
 * generator has is QUIET: a renamed field yields fewer items, not an error; a
 * new type shape yields a signature with a hole in it; a re-export that stops
 * being followed removes a type from the site while every page still builds.
 * `just docs-check` runs this so the build fails instead.
 *
 * Each assertion below is a defect that actually happened while writing it.
 */

import { inflateSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { buildInventory, inventoryRoleFor } from "./inventory.ts";
import { renderMarkdown } from "./markdown.ts";
import { build, isWebHref, type Page } from "./model.ts";
import { collectSymbols } from "./symbols.ts";

/** Relative to this file, so the check runs from anywhere. */
const json = (name: string) =>
	fileURLToPath(new URL(`../../../target/rustdoc-json/${name}.json`, import.meta.url));

// `model` first, as in `astro.config.mjs`: `lp` re-exports its `Model`, and the first module to
// publish a type in the shared id space is the one that renders it.
const MOUNTS = [
	{ name: "model", json: json("einheit"), module: "model" },
	{ name: "lp", json: json("einheit"), module: "lp" },
];

/** The base the site mounts the reference at — see `astro.config.mjs`. */
const BASE = "api/rust";

/** Items that must be on a page, with the module that must hold them. */
const EXPECTED: [string, string][] = [
	// The model module declares it in a private module and publishes it at its root.
	["Model", `${BASE}/model`],
	["solve", `${BASE}/lp/simplex`],
	["Options", `${BASE}/lp/simplex`],
	// Declared in a private module and published by `pub use` — the case that
	// made the first version of the walk miss most of the crate.
	["LpReopt", `${BASE}/lp/simplex`],
];

function main(): void {
	const pages = build(MOUNTS, "einheit", BASE);
	const problems: string[] = [];

	const entries = pages.flatMap((p) => p.entries.map((e) => [p, e] as const));
	if (pages.length < 20) problems.push(`only ${pages.length} pages — the walk stopped early`);
	if (entries.length < 100) problems.push(`only ${entries.length} items — re-exports are being dropped`);

	// Several modules may hold an item of the same name (`lp::ipm::solve` and
	// `lp::simplex::solve`), so look for it on the expected page.
	for (const [name, slug] of EXPECTED) {
		const named = entries.filter(([, e]) => e.name === name);
		if (named.length === 0) problems.push(`\`${name}\` is on no page`);
		else if (!named.some(([p]) => p.slug === slug)) {
			const on = named.map(([p]) => p.slug).join(", ");
			problems.push(`\`${name}\` is on ${on}, expected ${slug}`);
		}
	}

	// A type shape the renderer has not met prints a marker rather than lying;
	// it is still a hole in a signature and the build should not ship one.
	for (const [page, entry] of entries) {
		if (entry.signature.includes("unrendered")) {
			problems.push(`${page.slug}#${entry.anchor}: ${entry.signature}`);
		}
	}

	// Intra-doc links are the reference's connective tissue. If none resolved,
	// the id space has shifted under us and every `[`Type`]` is now plain text.
	const linked = pages.filter((p) =>
		p.entries.some((e) => e.docs.includes(`](/${BASE}/`)),
	).length;
	if (linked === 0) problems.push("no intra-doc link resolved on any page");

	// Every link that survives must land somewhere. An intra-doc link the walk
	// could not resolve used to ship as `href="Self::shipped"` — a relative URL
	// that 404s — and several hundred did, on a build that reported no error.
	const dead = deadLinks(pages);
	if (dead.length) {
		problems.push(`${dead.length} link(s) that resolve to no page or anchor:`);
		for (const d of dead.slice(0, 20)) problems.push(`  ${d}`);
	}

	// The three published artifacts. Each fails the same QUIET way the pages do —
	// an empty index, an inventory nobody can resolve against, an `llms.txt` that
	// says the crate has no API — and all three build without complaint.
	const symbols = collectSymbols(pages);
	if (symbols.length < entries.length) {
		problems.push(
			`${symbols.length} symbols for ${entries.length} items — the index is missing members`,
		);
	}
	for (const [name, slug] of EXPECTED) {
		// `some`, not `find`: two modules can publish the same short name, and
		// asserting on the first match tests which one sorts first, not whether the
		// index reaches the item.
		if (!symbols.some((s) => s.path.endsWith(`::${name}`) && s.page === slug)) {
			problems.push(`\`${name}\` is in no symbol entry on ${slug}`);
		}
	}
	if (!symbols.some((s) => s.kind === "method")) {
		problems.push("no method reached the symbol index — members are being dropped");
	}
	if (!symbols.some((s) => s.brief)) {
		problems.push("every brief is empty — the index is built after the docs became HTML");
	}
	// A brief is prose, and the two markers that say it is not are cheap to test
	// for: surviving markup, and a sentence cut mid-word.
	for (const symbol of symbols) {
		if (/[`*]|\]\(/.test(symbol.brief)) {
			problems.push(`${symbol.path}: brief still carries markup — ${symbol.brief}`);
			break;
		}
	}

	// Round-tripped, not merely produced: an inventory is bytes, so "it built" says
	// nothing about whether a reader can open it. Header, then the deflate stream,
	// then one well-formed line per symbol.
	const inventory = new Uint8Array(
		buildInventory(
			"einheit",
			"",
			symbols.map((symbol) => ({
				name: symbol.path,
				domain: "rust",
				role: inventoryRoleFor(symbol.kind),
				priority: 1,
				uri: symbol.anchor ? `#${symbol.anchor}` : "",
				dispname: symbol.path,
			})),
		),
	);
	let headerEnd = 0;
	for (let line = 0; line < 4; line += 1) {
		headerEnd = inventory.indexOf(0x0a, headerEnd) + 1;
	}
	const header = new TextDecoder().decode(inventory.subarray(0, headerEnd));
	if (!header.startsWith("# Sphinx inventory version 2")) {
		problems.push("the inventory's header is not a Sphinx v2 header");
	} else {
		const body = new TextDecoder()
			.decode(inflateSync(inventory.subarray(headerEnd)))
			.split("\n")
			.filter((line) => line.trim());
		if (body.length !== symbols.length) {
			problems.push(`inventory has ${body.length} lines for ${symbols.length} symbols`);
		}
		const malformed = body.filter((line) => !/^\S+ \S+:\S+ -?\d+ \S* .*$/.test(line));
		if (malformed.length) {
			problems.push(`${malformed.length} malformed inventory line(s): ${malformed[0]}`);
		}
	}

	const markdown = renderMarkdown(pages);
	if (!markdown.includes("## einheit::lp::simplex")) {
		problems.push("llms.txt is missing a module heading — the markdown render walked nothing");
	}
	if (!markdown.includes("```rust")) {
		problems.push("llms.txt carries no signature — the render dropped every item");
	}

	if (problems.length) {
		console.error("starlight-rustdoc check failed:");
		for (const p of problems) console.error(`  - ${p}`);
		process.exit(1);
	}
	console.log(
		`starlight-rustdoc: ${pages.length} pages, ${entries.length} items, ` +
			`${symbols.length} symbols, ${linked} pages carrying resolved links`,
	);
}

/**
 * Links in the pages' markdown whose destination is not followable: a bare path
 * (`Self::x`, `crate::simplex`), or a site path to a page or anchor this
 * reference does not render. External URLs are not fetched.
 */
function deadLinks(pages: Page[]): string[] {
	const anchors = new Map<string, Set<string>>();
	for (const page of pages) {
		const ids = new Set<string>();
		for (const entry of page.entries) {
			ids.add(entry.anchor);
			for (const group of entry.groups) {
				for (const member of group.members) ids.add(`${entry.anchor}.${member.name}`);
			}
		}
		anchors.set(page.slug, ids);
	}
	const texts = pages.flatMap((page) => [
		[page.slug, page.docs] as const,
		...page.children.map((c) => [page.slug, c.summary] as const),
		...page.entries.flatMap((e) => [
			[`${page.slug}#${e.anchor}`, e.docs] as const,
			...e.groups.flatMap((g) =>
				g.members.map((m) => [`${page.slug}#${e.anchor}.${m.name}`, m.docs] as const),
			),
		]),
	]);
	const dead: string[] = [];
	for (const [where, docs] of texts) {
		// Code is not prose: a `[i](j)` in an example is not a link.
		const prose = docs.replace(/^\s*```[\s\S]*?^\s*```/gm, "");
		const dests = [
			...[...prose.matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]),
			...[...prose.matchAll(/^[ ]{0,3}\[[^\]\n]+\]:[ \t]*(\S+)[ \t]*$/gm)].map((m) => m[1]),
		];
		for (const dest of dests) {
			if (!isWebHref(dest)) {
				dead.push(`${where}: ${dest}`);
				continue;
			}
			if (!dest.startsWith("/")) continue;
			const [path, anchor] = dest.split("#");
			const slug = path.replace(/^\/|\/$/g, "");
			const ids = anchors.get(slug);
			if (!ids) {
				if (slug.startsWith(`${BASE}/`) || slug === BASE) dead.push(`${where}: ${dest}`);
				continue;
			}
			if (anchor && !ids.has(anchor)) dead.push(`${where}: ${dest}`);
		}
	}
	return dead;
}

main();
