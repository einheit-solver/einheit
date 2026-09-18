/**
 * The whole Rust API surface as one markdown document, served at `<base>/llms.txt`.
 *
 * `starlight-llms-txt` walks the `docs` content collection, and this reference is
 * injected routes rather than content files — so it cannot see any of it. The
 * Python half renders its own for the same reason; this is the Rust one, and
 * without it a model handed `llms.txt` is told the project has no Rust API.
 *
 * Rendered from the pages **before** their doc comments become HTML, so what
 * ships is the markdown the crate's authors wrote.
 */

import type { Page } from "./model.ts";

/** Fence a signature as Rust so a reader — human or model — knows what it is. */
function code(signature: string): string {
	return signature ? ["```rust", signature, "```", ""].join("\n") : "";
}

function section(depth: number, title: string): string {
	return `${"#".repeat(depth)} ${title}\n`;
}

/**
 * One document, module by module, in the order the sidebar lists them.
 *
 * Members are included: a model asked "how do I set a time limit" needs
 * `Options::time_limit` to be in the text, and a summary that stops at the type
 * level answers that question wrongly or not at all.
 */
export function renderMarkdown(pages: Page[]): string {
	const out: string[] = [];
	for (const page of [...pages].sort((a, b) => a.slug.localeCompare(b.slug))) {
		out.push(section(2, page.title));
		if (page.docs.trim()) out.push(`${page.docs.trim()}\n`);
		for (const entry of page.entries) {
			out.push(section(3, `${entry.name} (${entry.kind})`));
			out.push(code(entry.signature));
			if (entry.deprecated) out.push(`**Deprecated:** ${entry.deprecated}\n`);
			if (entry.docs.trim()) out.push(`${entry.docs.trim()}\n`);
			if (entry.traits.length) {
				out.push(`**Implements:** ${entry.traits.join(", ")}\n`);
			}
			for (const group of entry.groups) {
				if (!group.members.length) continue;
				out.push(section(4, group.title));
				for (const member of group.members) {
					out.push(`- \`${member.signature ?? member.name}\``);
					const docs = member.docs.trim().replace(/\n+/g, " ");
					if (docs) out.push(`  ${docs}`);
				}
				out.push("");
			}
		}
	}
	return out.join("\n");
}
