/**
 * rustdoc's JSON for a set of crates → the pages this site renders.
 *
 * ONE PAGE PER MODULE, which is the unit a reader thinks in and the unit search
 * indexes well. rustdoc gives one page per item; a page per item here would be
 * ~765 files for this workspace, most of them a signature and two lines, and
 * would put a struct and the module explaining it in different search results.
 *
 * A MOUNT IS A MODULE: `einheit::lp` is the `lp` module of the `einheit` crate's
 * JSON, walked from that module and titled by its path. A mount may also name a
 * whole crate's JSON with no `module`, which walks from that crate's root. Ids are
 * keyed by the JSON file, so every mount read from one file shares one id space
 * and an intra-doc link from `lp` to `model` resolves to the page it landed on.
 */

import { readFileSync } from "node:fs";
import type { Crate, Item } from "./rustdoc-json.ts";
import { fnSignature, generics, type } from "./signature.ts";

/** The format this plugin was written against. */
export const FORMAT_VERSION = 60;

export interface Mount {
	/** The path segment the module is mounted at — `lp` for `einheit::lp`. */
	name: string;
	/** Path to the crate's rustdoc JSON. */
	json: string;
	/** The module of the crate's root the walk starts at; the crate root when absent. */
	module?: string;
}

export interface Member {
	name: string;
	signature?: string;
	docs: string;
	deprecated?: string;
}

export interface Entry {
	kind: "struct" | "enum" | "trait" | "function" | "constant" | "type" | "macro";
	name: string;
	anchor: string;
	signature: string;
	docs: string;
	deprecated?: string;
	groups: { title: string; members: Member[] }[];
	/** Trait implementations, by name — listed, not expanded. */
	traits: string[];
}

export interface Page {
	/** `api/lp/simplex` — the route, and the sidebar's key. */
	slug: string;
	/** `einheit::lp::simplex` — what the page calls itself. */
	title: string;
	docs: string;
	entries: Entry[];
	/** Child module slugs, for the page's own index. */
	children: { slug: string; name: string; summary: string }[];
	/** Items this module publishes that are documented elsewhere. */
	reexports: { name: string; href: string }[];
}

const KIND_ORDER: Entry["kind"][] = [
	"struct",
	"enum",
	"trait",
	"function",
	"type",
	"constant",
	"macro",
];

function isPublic(item: Item): boolean {
	return item.visibility === "public" || item.visibility === "default";
}

function inner(item: Item): [string, Record<string, unknown>] | null {
	const keys = Object.keys(item.inner ?? {});
	const key = keys[0];
	if (!key) return null;
	return [key, item.inner[key] as Record<string, unknown>];
}

/**
 * Doc-comment code fences say what a DOCTEST does, not what language it is.
 *
 * `no_run`, `ignore`, `should_panic`, `compile_fail`, `edition2021` and a bare
 * fence are all Rust to rustdoc, and none of them is a language any highlighter
 * knows — so every example in the reference rendered as plain text, and the
 * build said so 40 times ("The language no_run doesn't exist").
 */
const DOCTEST_FENCE =
	/^(\s*```)([\w,\s]*)$/gm;
const RUST_ATTRS = new Set([
	"",
	"rust",
	"no_run",
	"ignore",
	"should_panic",
	"compile_fail",
	"edition2015",
	"edition2018",
	"edition2021",
	"edition2024",
	"text",
]);

function fences(docs: string): string {
	return docs.replace(DOCTEST_FENCE, (whole, open: string, info: string) => {
		const attrs = info
			.split(",")
			.map((a) => a.trim())
			.filter(Boolean);
		if (attrs.length === 0) return `${open}rust`;
		if (attrs.every((a) => RUST_ATTRS.has(a))) {
			return `${open}rust`;
		}
		return whole;
	});
}

/** Markdown already rendered to HTML, back to something summarisable. */
function stripTags(html: string): string {
	return html.replace(/<[^>]+>/g, "").trim();
}

/**
 * The first sentence, for an index line.
 *
 * HEADINGS ARE SKIPPED, not taken. A crate's docs routinely open with one, and
 * a summary that is still a heading renders as an `<h1>` inside the index list
 * it was meant to annotate — which is what the reference's own front page did
 * on its first build.
 */
function summarise(docs: string): string {
	const block = docs
		.split("\n\n")
		.map((b) => b.trim())
		.find((b) => b.length > 0 && !b.startsWith("#"));
	const line = (block ?? "").replace(/\n/g, " ").trim();
	const stop = line.indexOf(". ");
	return stop === -1 ? line : line.slice(0, stop + 1);
}

export function build(mounts: Mount[], rootTitle: string, base: string): Page[] {
	const pages: Page[] = [];
	/** Every rendered item, so intra-doc links can find where it landed. */
	const located: Located = new Map();
	/** An entry and its members, located together — a link can target either. */
	const place = (mountName: string, id: number, slug: string, entry: Entry) => {
		located.set(`${mountName}:${id}`, { slug, anchor: entry.anchor });
		for (const group of entry.groups) {
			for (const member of group.members) {
				const memberId = memberIds.get(member);
				if (memberId == null) continue;
				located.set(`${mountName}:${memberId}`, {
					slug,
					anchor: `${entry.anchor}.${member.name}`,
				});
			}
		}
	};
	/**
	 * Doc strings waiting for every page to exist before their links resolve.
	 *
	 * The holder is the object whose `docs` will be rewritten, so the source item
	 * is not carried on the model. It used to be, as `__item`, and that is worse
	 * than untidy: the model is serialised into the page bundle, so every entry
	 * would have shipped its whole rustdoc record to the browser.
	 */
	const fixups: {
		holder: { docs: string };
		links: Item["links"];
		/** Which crate's id space `links` refers to. */
		mount: string;
	}[] = [];
	const summaryFixups: {
		child: Page["children"][number];
		links: Item["links"];
		mount: string;
	}[] = [];

	for (const mount of mounts) {
		let raw: string;
		try {
			raw = readFileSync(mount.json, "utf8");
		} catch (cause) {
			// Names the recipe rather than surfacing a bare ENOENT. The file is emitted by
			// `just docs-api-json` and is absent for two ordinary reasons: a fresh clone that has
			// never run it, and a `cargo clean`.
			throw new Error(
				`rustdoc JSON not found at ${mount.json}. Run \`just docs-api-json\` to emit it ` +
					`(\`just docs\`, \`docs-dev\` and \`docs-check\` all do this for you).`,
				{ cause },
			);
		}
		const crate = JSON.parse(raw) as Crate;
		if (crate.format_version !== FORMAT_VERSION) {
			// Loud on purpose. The format is unstable and versioned; a bump changes
			// field names, and a generator that carries on regardless produces pages
			// that are quietly missing half of what they claim to show.
			throw new Error(
				`rustdoc JSON is format_version ${crate.format_version}, this plugin ` +
					`reads ${FORMAT_VERSION} (${mount.json}). Re-read the shapes before bumping.`,
			);
		}
		const index = crate.index;
		/** The id space: one per JSON file, shared by every mount read from it. */
		const ns = mount.json;
		const key = (id: number) => `${ns}:${id}`;
		const get = (id: number): Item | undefined => index[String(id)];

		/** `use` items, resolved after every module has been walked. */
		const pendingUses: { page: Page; uses: { id: number; isGlob: boolean }[] }[] = [];

		const walk = (moduleId: number, path: string[]) => {
			const mod = get(moduleId);
			if (!mod) return;
			const body = (mod.inner as { module?: { items: number[] } }).module;
			if (!body) return;

			const slug = [base, ...path].join("/");
			// A module is its page, so a link to one — `[`crate::simplex`]` — lands on the top.
			located.set(key(moduleId), { slug, anchor: "" });
			const entries: Entry[] = [];
			const children: Page["children"] = [];

			const uses: { id: number; isGlob: boolean }[] = [];

			for (const id of body.items) {
				const item = get(id);
				if (!item || !isPublic(item)) continue;
				const parsed = inner(item);
				if (!parsed) continue;
				const [kind, data] = parsed;

				// A `use` carries no name of its own — `item.name` is null and the
				// name it publishes lives in the inner record — so it has to be read
				// before the name check below, not after. Checking first silently
				// dropped all 84 of the crate root's re-exports, which is where this
				// codebase keeps its public surface.
				if (kind === "use") {
					// RE-EXPORTS ARE THE API HERE. This codebase declares types in
					// private modules and publishes them with `pub use`, which rustdoc's
					// HTML inlines at the re-export site — so a walk that only renders
					// what a public module DECLARES misses most of the surface. `Carry`
					// was the tell: public, documented, and on no page.
					const u = data as { id: number | null; is_glob: boolean };
					if (u.id != null) uses.push({ id: u.id, isGlob: u.is_glob });
					continue;
				}

				if (!item.name) continue;

				if (kind === "module") {
					const child = {
						slug: [slug, item.name].join("/"),
						name: item.name,
						summary: summarise(item.docs ?? ""),
					};
					children.push(child);
					// The summary is a sentence of the module's docs, links and all.
					summaryFixups.push({ child, links: item.links, mount: ns });
					walk(id, [...path, item.name]);
					continue;
				}

				const entry = entryOf(kind, item, data, get, fixups, ns);
				if (!entry) continue;
				entries.push(entry);
				place(ns, id, slug, entry);
			}

			entries.sort(
				(a, b) =>
					KIND_ORDER.indexOf(a.kind) - KIND_ORDER.indexOf(b.kind) ||
					a.name.localeCompare(b.name),
			);

			const page: Page = {
				slug,
				title: [rootTitle, ...path].join("::"),
				docs: fences(mod.docs ?? ""),
				entries,
				children,
				reexports: [],
			};
			pages.push(page);
			if (uses.length) pendingUses.push({ page, uses });

			fixups.push({ holder: page, links: mod.links, mount: ns });
		};

		let start = crate.root;
		if (mount.module) {
			const root = get(crate.root);
			const rootBody = (root?.inner as { module?: { items: number[] } } | undefined)?.module;
			const found = rootBody?.items.find((id) => {
				const item = get(id);
				if (!item || item.name !== mount.module) return false;
				return !!(item.inner as { module?: unknown }).module;
			});
			if (found == null) {
				throw new Error(`no module \`${mount.module}\` at the root of ${mount.json}`);
			}
			start = found;
		}
		walk(start, [mount.name]);

		// Every module now exists, so "is this already on a page?" has a true
		// answer — which decides whether a re-export is rendered here or linked to
		// where it already is. Done during the walk, the answer depends on the
		// order modules happen to be visited, and the same type lands twice.
		for (const { page, uses } of pendingUses) {
			for (const { id, isGlob } of uses) {
				const targets = isGlob ? globItems(get(id), get) : [id];
				for (const targetId of targets) {
					const item = get(targetId);
					if (!item || !item.name || !isPublic(item)) continue;
					const already = located.get(key(targetId));
					if (already) {
						page.reexports.push({
							name: item.name,
							href: `/${already.slug}/#${already.anchor}`,
						});
						continue;
					}
					const parsed = inner(item);
					if (!parsed) continue;
					const entry = entryOf(parsed[0], item, parsed[1], get, fixups, ns);
					if (!entry) continue;
					page.entries.push(entry);
					place(ns, targetId, page.slug, entry);
				}
			}
			page.entries.sort(
				(a, b) =>
					KIND_ORDER.indexOf(a.kind) - KIND_ORDER.indexOf(b.kind) ||
					a.name.localeCompare(b.name),
			);
			page.reexports.sort((a, b) => a.name.localeCompare(b.name));
		}
	}

	// Every page exists now, so a link that points forward resolves as readily as
	// one that points back.
	for (const { holder, links, mount } of fixups) {
		holder.docs = resolveLinks(holder.docs, links, mount, located);
	}
	for (const { child, links, mount } of summaryFixups) {
		child.summary = resolveLinks(child.summary, links, mount, located);
	}

	// The reference's own front door. Without it `/api/` is the one path in the
	// tree that 404s, which is also the path everything else links to when it
	// means "the API docs".
	pages.unshift({
		slug: base,
		title: rootTitle,
		docs: "",
		entries: [],
		reexports: [],
		children: mounts.map((m) => {
			const root = pages.find((p) => p.slug === `${base}/${m.name}`);
			return {
				slug: `${base}/${m.name}`,
				name: m.name,
				summary: root ? summarise(stripTags(root.docs)) : "",
			};
		}),
	});

	return pages;
}

/** `pub use foo::*` — the module's own public items, as rustdoc inlines them. */
function globItems(
	target: Item | undefined,
	get: (id: number) => Item | undefined,
): number[] {
	const body = (target?.inner as { module?: { items: number[] } })?.module;
	if (!body) return [];
	return body.items.filter((id) => {
		const item = get(id);
		return !!item && isPublic(item) && !!item.name;
	});
}

type Located = Map<string, { slug: string; anchor: string }>;

/**
 * A destination the browser can follow as written: a URL, a site path, an anchor.
 *
 * The scheme is spelled out rather than matched as `word:`, because `Self::x`
 * and `crate::x` would pass that test — which is exactly the link that 404s.
 */
export function isWebHref(dest: string): boolean {
	return /^(https?:\/\/|mailto:|\/|#)/i.test(dest);
}

/**
 * Intra-doc links → links to wherever their targets were rendered.
 *
 * rustdoc's `links` map is keyed by the destination AS WRITTEN — `Self::Hard`
 * in `[`Hard`](Self::Hard)`, `` `Solution` `` in the shortcut `[`Solution`]`,
 * `crate::basis::SparseLu` in a `[`SparseLu`]: crate::basis::SparseLu`
 * definition — so every markdown link form is read here, not only the shortcut.
 *
 * NOTHING UNRESOLVED SURVIVES AS A LINK. A target that is not on this site — a
 * std type, a private item — keeps its text and loses its brackets. Left as
 * markdown, `[`x`](Self::x)` becomes `href="Self::x"`: a relative URL the
 * browser resolves against the page and a reader follows to a 404. Hundreds of
 * those shipped before this rule; `check.ts` fails the build on one.
 */
export function resolveLinks(
	docs: string,
	links: Item["links"],
	mountName: string,
	located: Located,
): string {
	if (!docs) return "";
	const map = links ?? {};
	const href = (dest: string): string | null => {
		const id = map[dest];
		if (id == null) return null;
		const target = located.get(`${mountName}:${id}`);
		if (!target) return null;
		return target.anchor ? `/${target.slug}/#${target.anchor}` : `/${target.slug}/`;
	};
	// Fenced code is left alone: a `[i](j)` in an example is Rust, not a link.
	return docs
		.split(/(^\s*```[\s\S]*?^\s*```)/m)
		.map((part, i) => (i % 2 === 1 ? part : prose(part)))
		.join("");

	function prose(text: string): string {
		// 1. Definitions — `[label]: dest`. Resolved in place, or dropped with the
		//    label remembered, so the uses of that label below lose their brackets.
		const defined = new Set<string>();
		const dead = new Set<string>();
		let out = text.replace(
			// The destination must end the line: `[`x`]: measured, it…` opening a
			// paragraph is prose, not a definition, and CommonMark agrees.
			/^([ ]{0,3})\[([^\]\n]+)\]:[ \t]*(\S+)[ \t]*$/gm,
			(whole, indent: string, label: string, dest: string) => {
				const norm = label.toLowerCase();
				if (isWebHref(dest)) {
					defined.add(norm);
					return whole;
				}
				const url = href(dest);
				if (url) {
					defined.add(norm);
					return `${indent}[${label}]: ${url}`;
				}
				dead.add(norm);
				return "";
			},
		);

		// 2. Inline — `[text](dest)`.
		out = out.replace(
			/\[([^\]\n]+)\]\(([^)\s]+)\)/g,
			(whole, label: string, dest: string) => {
				if (isWebHref(dest)) return whole;
				const url = href(dest);
				return url ? `[${label}](${url})` : label;
			},
		);

		// 3. Full reference — `[text][label]`, `[text][]`.
		out = out.replace(
			/\[([^\]\n]+)\]\[([^\]\n]*)\]/g,
			(whole, label: string, ref: string) => {
				const key = ref || label;
				if (defined.has(key.toLowerCase())) return whole;
				const url = href(key);
				if (url) return `[${label}](${url})`;
				// Markdown links it only through a definition; with none, it is prose.
				return dead.has(key.toLowerCase()) || key in map ? label : whole;
			},
		);

		// 4. Shortcut — `[label]`, not followed by `(`, `[` or `:`.
		out = out.replace(/\[([^\]\n]+)\](?![(\[:])/g, (whole, label: string) => {
			if (defined.has(label.toLowerCase())) return whole;
			const url = href(label);
			if (url) return `[${label}](${url})`;
			if (dead.has(label.toLowerCase()) || label in map) return label;
			// Not a link at all — `[0, 1]` in prose — unless it is a lone code span,
			// which only an intra-doc link to something off-site is written as.
			return /^`[^`]+`$/.test(label) ? label : whole;
		});
		return out;
	}
}

type Fixups = {
	holder: { docs: string };
	links: Item["links"];
	mount: string;
}[];

function entryOf(
	kind: string,
	item: Item,
	data: Record<string, unknown>,
	get: (id: number) => Item | undefined,
	fixups: Fixups,
	mount: string,
): Entry | null {
	const name = item.name as string;
	const docs = fences(item.docs ?? "");
	const deprecated = item.deprecation
		? (item.deprecation.note ?? "Deprecated")
		: undefined;
	const base = { name, anchor: name, docs, deprecated, groups: [], traits: [] };
	/** Every doc string this entry owns, so links resolve once pages exist. */
	const record = (entry: Entry): Entry => {
		fixups.push({ holder: entry, links: item.links, mount });
		for (const group of entry.groups) {
			for (const member of group.members) {
				fixups.push({ holder: member, links: memberLinks.get(member) ?? null, mount });
			}
		}
		return entry;
	};

	switch (kind) {
		case "struct": {
			const g = data.generics as never;
			const entry: Entry = {
				...base,
				kind: "struct",
				signature: `pub struct ${name}${generics(g)}`,
				groups: [],
				traits: [],
			};
			const fieldIds =
				((data.kind as { plain?: { fields: number[] } }).plain?.fields ?? []) as number[];
			const fields = fieldIds
				.map(get)
				.filter((f): f is Item => !!f && isPublic(f) && !!f.name)
				.map((f) => {
					const member: Member = {
						name: f.name as string,
						signature: `${f.name}: ${type((f.inner as { struct_field: never }).struct_field)}`,
						docs: fences(f.docs ?? ""),
					};
					memberLinks.set(member, f.links);
					memberIds.set(member, f.id);
					return member;
				});
			if (fields.length) entry.groups.push({ title: "Fields", members: fields });
			addImpls(entry, (data.impls as number[]) ?? [], get);
			return record(entry);
		}
		case "enum": {
			const entry: Entry = {
				...base,
				kind: "enum",
				signature: `pub enum ${name}${generics(data.generics as never)}`,
				groups: [],
				traits: [],
			};
			const variants = ((data.variants as number[]) ?? [])
				.map(get)
				.filter((v): v is Item => !!v && !!v.name)
				.map((v) => {
					const member: Member = { name: v.name as string, docs: fences(v.docs ?? "") };
					memberLinks.set(member, v.links);
					memberIds.set(member, v.id);
					return member;
				});
			if (variants.length) entry.groups.push({ title: "Variants", members: variants });
			addImpls(entry, (data.impls as number[]) ?? [], get);
			return record(entry);
		}
		case "trait": {
			const entry: Entry = {
				...base,
				kind: "trait",
				signature: `pub trait ${name}${generics(data.generics as never)}`,
				groups: [],
				traits: [],
			};
			const members = ((data.items as number[]) ?? [])
				.map(get)
				.filter((m): m is Item => !!m && !!m.name)
				.map((m) => memberOf(m));
			if (members.length) entry.groups.push({ title: "Required and provided", members });
			return record(entry);
		}
		case "function": {
			return record({
				...base,
				kind: "function",
				signature: `pub ${fnSignature(name, data.sig as never, data.generics as never, data.header as never)}`,
				groups: [],
				traits: [],
			});
		}
		case "constant": {
			const c = data as { type: never; const?: { expr?: string } };
			return record({
				...base,
				kind: "constant",
				signature: `pub const ${name}: ${type(c.type)}`,
				groups: [],
				traits: [],
			});
		}
		case "type_alias": {
			return record({
				...base,
				kind: "type",
				signature: `pub type ${name}${generics(data.generics as never)} = ${type(data.type as never)}`,
				groups: [],
				traits: [],
			});
		}
		default:
			return null;
	}
}

/** Inherent methods are shown; trait impls are named. */
function addImpls(
	entry: Entry,
	implIds: number[],
	get: (id: number) => Item | undefined,
): void {
	const methods: Member[] = [];
	const traits = new Set<string>();
	for (const id of implIds) {
		const impl = get(id);
		const body = (impl?.inner as {
			impl?: {
				trait: { path: string } | null;
				items: number[];
				is_synthetic?: boolean;
				blanket_impl?: unknown;
			};
		})?.impl;
		if (!body) continue;
		if (body.trait) {
			// A blanket impl (`impl<T> Borrow<T> for T`) and an auto-derived marker
			// are true of everything, so listing them says nothing about THIS type
			// and buries the handful that do — Clone, Debug, the ones a reader is
			// actually checking for.
			if (!body.is_synthetic && !body.blanket_impl) {
				traits.add(body.trait.path.split("::").pop() as string);
			}
			continue;
		}
		for (const memberId of body.items) {
			const m = get(memberId);
			if (!m || !m.name || !isPublic(m)) continue;
			methods.push(memberOf(m));
		}
	}
	methods.sort((a, b) => a.name.localeCompare(b.name));
	if (methods.length) entry.groups.push({ title: "Methods", members: methods });
	entry.traits = [...traits].sort();
}

/** A member's own link map, kept beside it rather than on it. */
const memberLinks = new WeakMap<Member, Item["links"]>();
/** A member's rustdoc id, so a link to a field or method can find its anchor. */
const memberIds = new WeakMap<Member, number>();

function memberOf(m: Item): Member {
	const parsed = inner(m);
	const [kind, data] = parsed ?? ["", {}];
	const name = m.name as string;
	let signature: string | undefined;
	if (kind === "function") {
		signature = fnSignature(name, data.sig as never, data.generics as never, data.header as never);
	} else if (kind === "assoc_type") {
		signature = `type ${name}`;
	} else if (kind === "assoc_const") {
		signature = `const ${name}: ${type((data as { type: never }).type)}`;
	}
	const member: Member = { name, signature, docs: fences(m.docs ?? "") };
	memberLinks.set(member, m.links);
	memberIds.set(member, m.id);
	return member;
}
