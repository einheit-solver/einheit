/**
 * A Sphinx `objects.inv` for the Rust reference.
 *
 * Format (version 2): four plain-text header lines, then a zlib stream of one
 * line per object —
 *
 * ```
 * # Sphinx inventory version 2
 * # Project: einheit
 * # Version:
 * # The remainder of this file is compressed using zlib.
 * <name> <domain>:<role> <priority> <uri> <dispname>
 * ```
 *
 * The point is not Sphinx itself: an inventory is how another project's docs
 * cross-link into ours **by symbol name**, so `einheit::lp::simplex::Options`
 * resolves to the page and anchor that documents it without anyone hard-coding
 * a URL that our next reorganisation breaks. The Python half publishes one; a
 * reader arriving from a Rust project should not be the one who cannot link.
 *
 * `$` in a URI stands for the object's own name and a `dispname` of `-` means
 * "same as the name". Both are size optimisations every reader expands, and we
 * apply the second: a Rust path is its own display name.
 */

import { deflateSync } from "node:zlib";

import type { SymbolKind } from "./symbols.ts";

export interface InventoryEntry {
	name: string;
	domain: string;
	role: string;
	priority: number;
	/** Relative to the inventory's own directory — anchor included. */
	uri: string;
	dispname: string;
}

/**
 * Kind to Sphinx role, in the `rust` domain.
 *
 * The role names are `sphinxcontrib-rust`'s, which is the only Rust domain in
 * general use — so an inventory we emit resolves against the roles a Sphinx
 * project already writes (`:rust:struct:`, `:rust:trait:`). A kind with no
 * counterpart falls back to `struct` rather than inventing a role no reader's
 * toolchain knows.
 */
export function inventoryRoleFor(kind: SymbolKind): string {
	switch (kind) {
		case "module":
			return "mod";
		case "function":
		case "method":
			return "fn";
		case "constant":
			return "const";
		case "type":
			return "type";
		case "macro":
			return "macro";
		case "enum":
			return "enum";
		case "trait":
			return "trait";
		case "variant":
		case "field":
		case "struct":
			return "struct";
	}
}

const HEADER = [
	"# Sphinx inventory version 2",
	"# Project: {project}",
	"# Version: {version}",
	"# The remainder of this file is compressed using zlib.",
];

/**
 * The whole file, header plus the deflated body.
 *
 * Returns a real `ArrayBuffer` rather than a view over one: a `Uint8Array` is a
 * valid `Response` body at runtime, but since TypeScript 5.7 typed it over
 * `ArrayBufferLike` it no longer satisfies `BodyInit`, and allocating the exact
 * buffer says that plainly where a cast would hide it.
 */
export function buildInventory(
	project: string,
	version: string,
	entries: InventoryEntry[],
): ArrayBuffer {
	const header = HEADER.join("\n")
		.replace("{project}", project)
		.replace("{version}", version);
	const body = entries
		.map((entry) => {
			const dispname = entry.dispname === entry.name ? "-" : entry.dispname;
			return `${entry.name} ${entry.domain}:${entry.role} ${entry.priority} ${entry.uri} ${dispname}`;
		})
		.sort()
		.join("\n");
	const head = new TextEncoder().encode(`${header}\n`);
	const deflated = deflateSync(new TextEncoder().encode(`${body}\n`));
	const buffer = new ArrayBuffer(head.length + deflated.length);
	const out = new Uint8Array(buffer);
	out.set(head, 0);
	out.set(deflated, head.length);
	return buffer;
}
