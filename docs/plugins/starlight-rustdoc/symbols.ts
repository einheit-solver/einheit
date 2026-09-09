/**
 * The flat symbol index behind the reference's search box, its inventory and its
 * `llms.txt`.
 *
 * One list, three consumers — deliberately. The Python half publishes the same
 * three artifacts from one model, and a reader who searches for `Options`, a
 * Sphinx project that cross-links to it, and a model handed the whole surface
 * should all be looking at the same set of names. Building each from its own
 * walk is how they come to disagree about what the crate contains.
 *
 * Collected from the pages **before** their doc comments are rendered to HTML,
 * so a brief is a sentence of prose rather than a fragment of markup with the
 * tags stripped back out.
 */

import type { Page } from "./model.ts";

/** What a Rust item is, for the search box and the inventory's role map. */
export type SymbolKind =
	| "module"
	| "struct"
	| "enum"
	| "trait"
	| "function"
	| "constant"
	| "type"
	| "macro"
	| "method"
	| "variant"
	| "field";

export interface SymbolEntry {
	/** `einheit::lp::simplex::Options` — how a reader writes the item. */
	path: string;
	kind: SymbolKind;
	/** The page slug that holds it, e.g. `api/rust/lp/simplex`. */
	page: string;
	/** In-page anchor; empty for a module, which *is* its page. */
	anchor: string;
	/** One line of prose, plain text. */
	brief: string;
}

/**
 * A member's kind, from the group it was rendered under.
 *
 * `model.ts` groups an item's members by a human title (`Methods`, `Variants`,
 * `Fields`), which is the only kind information rustdoc's JSON survives into
 * here. Anything unrecognised is a method: it is the common case, and a wrong
 * role in an inventory costs a reader a link, where a dropped entry costs them
 * the symbol.
 */
function memberKind(groupTitle: string): SymbolKind {
	const title = groupTitle.toLowerCase();
	if (title.includes("variant")) return "variant";
	if (title.includes("field")) return "field";
	return "method";
}

/**
 * The first sentence of a doc comment, as plain text.
 *
 * Markdown in, prose out: intra-doc links keep their text, inline code loses its
 * backticks, and a leading blockquote or heading is dropped rather than shown as
 * punctuation. Truncated on a word boundary so a brief never ends mid-word.
 */
export function brief(docs: string, limit = 160): string {
	const firstBlock = docs
		.split(/\n\s*\n/)
		.map((block) => block.trim())
		.find((block) => block && !block.startsWith("#") && !block.startsWith(">"));
	if (!firstBlock) return "";

	const text = firstBlock
		.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1") // [text](href)
		.replace(/\[`?([^\]`]+)`?\]/g, "$1") // [`Type`] intra-doc shorthand
		.replace(/`([^`]*)`/g, "$1")
		// Both weights. Single-asterisk emphasis is the one that bit — a brief
		// reading "the primal *infeasibility* the solve starts from" is markup in
		// what the search box renders as text — and an EMPTY span is the other:
		// `crates/` carries doc comments opening on a bare `****`, and a cleaner
		// that only handles spans with content leaves those four characters in.
		.replace(/\*\*([^*]+)\*\*/g, "$1")
		.replace(/\*([^*]+)\*/g, "$1")
		.replace(/\*+/g, "")
		.replace(/\s+/g, " ")
		.trim();

	// A sentence ends at `. ` — not at every `.`, which would cut `einheit::lp`
	// and every decimal in a doc comment.
	const stop = text.search(/\.(\s|$)/);
	const sentence = stop === -1 ? text : text.slice(0, stop + 1);
	if (sentence.length <= limit) return sentence;
	const cut = sentence.lastIndexOf(" ", limit);
	return `${sentence.slice(0, cut === -1 ? limit : cut)}…`;
}

/** Every module, item and member the reference renders, in page order. */
export function collectSymbols(pages: Page[]): SymbolEntry[] {
	const symbols: SymbolEntry[] = [];
	for (const page of pages) {
		symbols.push({
			path: page.title,
			kind: "module",
			page: page.slug,
			anchor: "",
			brief: brief(page.docs),
		});
		for (const entry of page.entries) {
			symbols.push({
				path: `${page.title}::${entry.name}`,
				kind: entry.kind,
				page: page.slug,
				anchor: entry.anchor,
				brief: brief(entry.docs),
			});
			for (const group of entry.groups) {
				const kind = memberKind(group.title);
				for (const member of group.members) {
					symbols.push({
						path: `${page.title}::${entry.name}::${member.name}`,
						kind,
						page: page.slug,
						anchor: `${entry.anchor}.${member.name}`,
						brief: brief(member.docs),
					});
				}
			}
		}
	}
	return symbols;
}
