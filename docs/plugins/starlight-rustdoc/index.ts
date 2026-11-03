/**
 * starlight-rustdoc — the Rust API reference as pages of this site.
 *
 * The shape is the one `starlight-pydocs` uses for Python: an extractor reads
 * the package, the plugin renders the result with Astro components on injected
 * routes, one page per module, and the sidebar mirrors the module tree. What
 * changes is the extractor — `cargo rustdoc --output-format json` instead of
 * Griffe — and the stitching that JSON needs (see `model.ts`).
 *
 * WHY A PLUGIN AND NOT GENERATED MARKDOWN. Files written into the content
 * directory would be build output living in the source tree, stale whenever the
 * crate changed without a regeneration, and a second thing to gitignore and
 * remember. Injected routes have no such copy: the pages exist for the length of
 * the build and are derived from the JSON every time.
 *
 * WHAT IT BUYS, and the reason the issue was filed at all: these are ordinary
 * site pages, so the header, the sidebar, the theme switch and — the point —
 * Pagefind's index are the site's own. One search box finds a guide page and a
 * struct, which two separate documentation systems cannot do however carefully
 * one is themed to look like the other.
 */

import { fileURLToPath } from "node:url";
import { createMarkdownProcessor } from "@astrojs/markdown-remark";
import type { StarlightPlugin } from "@astrojs/starlight/types";
import { build, type Mount, type Page } from "./model.ts";
import { renderMarkdown } from "./markdown.ts";
import { collectSymbols, type SymbolEntry } from "./symbols.ts";

export interface RustdocOptions {
	/** Crates to document, and where each is mounted in the path. */
	crates: Mount[];
	/** The name the mounted crates hang off — `einheit`. */
	root: string;
	/**
	 * URL base for the generated pages, relative to the site root.
	 * Default `api/<root>`. Named and defaulted as `starlight-pydocs` does, so
	 * the two references can be placed with one convention rather than two.
	 */
	base?: string;
	/** Sidebar label for the generated group. */
	label?: string;
	/** Start the generated group collapsed; it still opens on its own pages. Default `false`. */
	collapsed?: boolean;
}

/**
 * Drop this into the site's `sidebar` where the reference should appear.
 *
 * It is matched by identity rather than by label, so it can be moved or
 * relabelled without the plugin losing track of it, and a site that forgets to
 * place it gets a build-time error rather than a reference nobody can navigate
 * to.
 */
export const rustdocSidebarGroup = {
	label: "API reference",
	items: [] as { label: string; link: string }[],
};

export default function starlightRustdoc(
	options: RustdocOptions,
): StarlightPlugin {
	return {
		name: "starlight-rustdoc",
		hooks: {
			async "config:setup"({
				astroConfig,
				command,
				config,
				updateConfig,
				addIntegration,
				logger,
			}) {
				// `sync` and `preview` neither build pages nor need extraction —
				// the same guard `starlight-pydocs` uses, and the reason a preview
				// does not re-read the JSON.
				if (command !== "build" && command !== "dev") return;

				const base = (options.base ?? `api/${options.root}`).replace(
					/^\/+|\/+$/g,
					"",
				);
				// Against the PROJECT ROOT, never the working directory. The paths are
				// written in the site's own config, so they read as relative to it —
				// and the same config is loaded by `astro build` from docs/ and by a
				// checker run from the repo root.
				const crates = options.crates.map((crate) => ({
					...crate,
					json: fileURLToPath(new URL(crate.json, astroConfig.root)),
				}));
				const pages = build(crates, options.root, base);
				// BEFORE `renderAll`. The symbol index and `llms.txt` want the
				// markdown the crate's authors wrote; taking them afterwards means
				// stripping tags back out of HTML to get a sentence, which is both
				// lossy and a second markdown flavour nobody chose.
				const symbols = collectSymbols(pages);
				const llms = renderMarkdown(pages);
				await renderAll(pages);
				logger.info(
					`${pages.length} module pages, ${symbols.length} symbols from ` +
						`${options.crates.length} crates`,
				);

				const group = {
					label: options.label ?? rustdocSidebarGroup.label,
					collapsed: options.collapsed ?? false,
					items: sidebarItems(pages),
				};
				// ANYWHERE IN THE TREE, not just at the top level. The placeholder's
				// whole point is that the reference sits beside the guides for its own
				// language — under "Rust library" here — and a top-level-only swap
				// makes that placement impossible, which is how this was found.
				let placed = false;
				const fill = (entries: unknown[]): unknown[] =>
					entries.map((entry) => {
						if (entry === rustdocSidebarGroup) {
							placed = true;
							return group;
						}
						if (entry && typeof entry === "object" && "items" in entry) {
							const nested = entry as { items?: unknown[] };
							if (Array.isArray(nested.items)) {
								return { ...nested, items: fill(nested.items) };
							}
						}
						return entry;
					});
				const sidebar = fill(config.sidebar ?? []);
				if (!placed) {
					throw new Error(
						"starlight-rustdoc: `rustdocSidebarGroup` is not in the sidebar. " +
							"Place it where the reference should appear.",
					);
				}
				updateConfig({ sidebar: sidebar as typeof config.sidebar });

				addIntegration({
					name: "starlight-rustdoc",
					hooks: {
						"astro:config:setup"({ injectRoute, updateConfig: updateAstro }) {
							updateAstro({
								vite: {
									plugins: [
										virtualData({ pages, symbols, llms, base, root: options.root }),
									],
								},
							});
							// The three artifacts go in FIRST. Astro matches injected routes in
							// order, and `[...slug]` below matches `symbols.json` too — the
							// reference would answer its own index route for all three and
							// serve a module page where an inventory was asked for.
							for (const [file, entrypoint] of [
								["symbols.json", "./symbols-route.ts"],
								["objects.inv", "./inventory-route.ts"],
								["llms.txt", "./llms-route.ts"],
							] as const) {
								injectRoute({
									pattern: `/${base}/${file}`,
									entrypoint: fileURLToPath(new URL(entrypoint, import.meta.url)),
									prerender: true,
								});
							}
							injectRoute({
								// SCOPED TO THIS REFERENCE'S BASE. A catch-all at `/api/` would
								// swallow every other reference mounted under it — the Python
								// one included, which lives at `api/python`.
								pattern: `/${base}/[...slug]`,
								entrypoint: fileURLToPath(new URL("./Route.astro", import.meta.url)),
								prerender: true,
							});
						},
					},
				});
			},
		},
	};
}

/**
 * Doc comments are markdown and are rendered ONCE, here, with the site's own
 * processor — so a code block in a doc comment is highlighted the way a code
 * block in a guide is, and the two halves cannot drift into different markdown
 * flavours.
 */
async function renderAll(pages: Page[]): Promise<void> {
	const processor = await createMarkdownProcessor({});
	const render = async (md: string) =>
		md ? (await processor.render(md)).code : "";
	for (const page of pages) {
		page.docs = await render(page.docs);
		for (const child of page.children) child.summary = await render(child.summary);
		for (const entry of page.entries) {
			entry.docs = await render(entry.docs);
			for (const group of entry.groups) {
				for (const member of group.members) member.docs = await render(member.docs);
			}
		}
	}
}

/** The module tree, as Starlight sidebar entries. */
function sidebarItems(pages: Page[]) {
	return pages
		.slice()
		.sort((a, b) => a.slug.localeCompare(b.slug))
		.map((page) => ({
			label: page.title.split("::").slice(1).join("::") || page.title,
			link: `/${page.slug}/`,
		}));
}

/** The build's data, handed to the route components without touching the filesystem. */
function virtualData(data: {
	pages: Page[];
	symbols: SymbolEntry[];
	llms: string;
	base: string;
	root: string;
}) {
	const id = "virtual:starlight-rustdoc";
	const resolved = `\0${id}`;
	return {
		name: "starlight-rustdoc-data",
		resolveId(source: string) {
			return source === id ? resolved : null;
		},
		load(source: string) {
			if (source !== resolved) return null;
			return Object.entries(data)
				.map(([key, value]) => `export const ${key} = ${JSON.stringify(value)};`)
				.join("\n");
		},
	};
}
