/**
 * The pages, as the route component sees them.
 *
 * The module exists only inside the build — a vite plugin answers for it (see
 * `index.ts`) — so this is what tells `astro check` it is not a missing import.
 */
declare module "virtual:starlight-rustdoc" {
	import type { Page } from "./model.ts";
	export const pages: Page[];
}
