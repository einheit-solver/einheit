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

import { fileURLToPath } from "node:url";
import { build } from "./model.ts";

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

	if (problems.length) {
		console.error("starlight-rustdoc check failed:");
		for (const p of problems) console.error(`  - ${p}`);
		process.exit(1);
	}
	console.log(
		`starlight-rustdoc: ${pages.length} pages, ${entries.length} items, ` +
			`${linked} pages carrying resolved links`,
	);
}

main();
