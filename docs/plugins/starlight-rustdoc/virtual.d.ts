/**
 * The reference's build-time data, as the route components see it.
 *
 * The module exists only inside the build — a vite plugin answers for it (see
 * `index.ts`) — so this is what tells `astro check` it is not a missing import.
 */
declare module "virtual:starlight-rustdoc" {
	import type { Page } from "./model.ts";
	import type { SymbolEntry } from "./symbols.ts";
	export const pages: Page[];
	/** Every module, item and member, flat — the search box, inventory and llms.txt read it. */
	export const symbols: SymbolEntry[];
	/** The reference's URL base, without leading or trailing slashes. */
	export const base: string;
	/** The name the mounted crates hang off. */
	export const root: string;
	/** The whole surface as markdown, rendered before the doc comments became HTML. */
	export const llms: string;
}
