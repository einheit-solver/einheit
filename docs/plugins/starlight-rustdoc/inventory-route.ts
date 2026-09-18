/**
 * `<base>/objects.inv` — this reference's Sphinx inventory.
 *
 * URIs are relative to the inventory's own directory, which is the reference's
 * base, so the base prefix is stripped and the page keeps its trailing slash —
 * the same convention the Python half follows, so a project consuming both
 * inventories meets one shape.
 */

import type { APIRoute } from "astro";
import { base, root, symbols } from "virtual:starlight-rustdoc";

import { buildInventory, type InventoryEntry, inventoryRoleFor } from "./inventory.ts";

export const prerender = true;

export const GET: APIRoute = () => {
	const entries: InventoryEntry[] = symbols.map((symbol) => {
		const relative =
			symbol.page === base ? "" : `${symbol.page.slice(base.length + 1)}/`;
		return {
			name: symbol.path,
			domain: "rust",
			role: inventoryRoleFor(symbol.kind),
			priority: 1,
			uri: symbol.anchor === "" ? relative : `${relative}#${symbol.anchor}`,
			dispname: symbol.path,
		};
	});
	return new Response(buildInventory(root, "", entries), {
		headers: { "content-type": "application/octet-stream" },
	});
};
