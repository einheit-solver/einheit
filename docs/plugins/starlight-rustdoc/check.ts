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
import { build } from "./model.ts";
import { collectSymbols } from "./symbols.ts";

/** Relative to this file, so the check runs from anywhere. */
const json = (name: string) =>
	fileURLToPath(new URL(`../../../target/rustdoc-json/${name}.json`, import.meta.url));

const MOUNTS = [
	{ name: "lp", json: json("einheit_lp") },
	{ name: "mip", json: json("einheit_mip") },
];

/** The base the site mounts the reference at — see `astro.config.mjs`. */
const BASE = "api/rust";

/** Items that must be on a page, with the module that must hold them. */
const EXPECTED: [string, string][] = [
	["Lp", `${BASE}/lp/model`],
	["solve", `${BASE}/lp/simplex`],
	["Options", `${BASE}/lp/simplex`],
	// Declared in a private module and published by `pub use` — the case that
	// made the first version of the walk miss most of the crate.
	["Carry", `${BASE}/lp/simplex`],
];

function main(): void {
	const pages = build(MOUNTS, "einheit", BASE);
	const problems: string[] = [];

	const entries = pages.flatMap((p) => p.entries.map((e) => [p, e] as const));
	if (pages.length < 20) problems.push(`only ${pages.length} pages — the walk stopped early`);
	if (entries.length < 100) problems.push(`only ${entries.length} items — re-exports are being dropped`);

	for (const [name, slug] of EXPECTED) {
		const found = entries.find(([, e]) => e.name === name);
		if (!found) problems.push(`\`${name}\` is on no page`);
		else if (found[0].slug !== slug) {
			problems.push(`\`${name}\` is on ${found[0].slug}, expected ${slug}`);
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
		// `some`, not `find`: two modules can publish the same short name — `Carry`
		// is both a simplex type and an adaptive one — and asserting on the first
		// match tests which one sorts first, not whether the index reaches the item.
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

main();
