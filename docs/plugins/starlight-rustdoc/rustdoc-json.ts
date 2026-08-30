/**
 * The parts of rustdoc's JSON this plugin reads.
 *
 * Deliberately partial. The format is unstable and versioned — `format_version`
 * is checked once at load — so typing only what is consumed keeps the surface
 * that can break as small as the surface that is used.
 */

export interface Crate {
	root: number;
	format_version: number;
	index: Record<string, Item>;
	paths: Record<string, { crate_id: number; path: string[]; kind: string }>;
	external_crates: Record<string, { name: string; html_root_url: string | null }>;
}

export interface Item {
	id: number;
	crate_id: number;
	name: string | null;
	docs: string | null;
	/** Link text → the id it resolves to, for intra-doc links. */
	links: Record<string, number> | null;
	visibility: string | { restricted: unknown };
	deprecation: { since?: string | null; note?: string | null } | null;
	inner: Record<string, never> & Record<string, unknown>;
}

export interface Sig {
	inputs: [string, RustType][];
	output: RustType | null;
}

export interface Generics {
	params: { name: string; kind?: Record<string, unknown> }[];
	where_predicates: unknown[];
}

// The type union, as far as this renderer goes.
//
// NO CATCH-ALL MEMBER. `| Record<string, unknown>` looks like the honest way to
// admit the union is partial, and it silently defeats narrowing on every other
// member: `"array" in t` then narrows to the catch-all and `t.array` is
// `unknown`. A shape this list does not have is handled where it arrives —
// `signature.ts` prints a visible marker for it — not by widening the type.
export type RustType =
	| string
	| { primitive: string }
	| { generic: string }
	| { resolved_path: { path: string; id: number; args?: unknown } }
	| { borrowed_ref: { lifetime: string | null; is_mutable: boolean; type: RustType } }
	| { raw_pointer: { is_mutable: boolean; type: RustType } }
	| { slice: RustType }
	| { array: { type: RustType; len: string } }
	| { tuple: RustType[] }
	| { impl_trait: unknown[] }
	| { dyn_trait: { traits: { trait: { path: string; args?: unknown } }[] } }
	| { qualified_path: { self_type: RustType; trait: { path: string } | null; name: string } }
	| { function_pointer: { sig: Sig } }
	| { infer: unknown };
