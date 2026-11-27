/**
 * rustdoc's JSON type language, rendered back into Rust.
 *
 * The JSON gives types as a small recursive tagged union; a signature is that
 * union printed. Nothing here is clever — the value is in covering the shapes
 * the crates actually use and in FAILING VISIBLY rather than silently when a
 * new one appears, because a silently dropped type reads as a signature that
 * says something the code does not.
 */

import type { Generics, RustType, Sig } from "./rustdoc-json.ts";

/** A path as rustdoc emits it — `crate::model::Model` — shown as its last segment. */
function short(path: string): string {
	const last = path.split("::").pop();
	return last && last.length > 0 ? last : path;
}

function args(a: unknown): string {
	if (!a || typeof a !== "object") return "";
	const angle = (a as { angle_bracketed?: { args?: unknown[] } })
		.angle_bracketed;
	if (!angle?.args?.length) return "";
	const inner = angle.args
		.map((arg) => {
			if (arg && typeof arg === "object" && "type" in arg) {
				return type((arg as { type: RustType }).type);
			}
			if (arg && typeof arg === "object" && "lifetime" in arg) {
				return String((arg as { lifetime: string }).lifetime);
			}
			return "_";
		})
		.filter(Boolean);
	return inner.length ? `<${inner.join(", ")}>` : "";
}

export function type(t: RustType | null | undefined): string {
	if (t == null) return "";
	if (typeof t === "string") return t;
	if ("primitive" in t) return t.primitive;
	if ("generic" in t) return t.generic;
	if ("resolved_path" in t) {
		return short(t.resolved_path.path) + args(t.resolved_path.args);
	}
	if ("borrowed_ref" in t) {
		const r = t.borrowed_ref;
		const life = r.lifetime ? `${r.lifetime} ` : "";
		return `&${life}${r.is_mutable ? "mut " : ""}${type(r.type)}`;
	}
	if ("raw_pointer" in t) {
		const r = t.raw_pointer;
		return `*${r.is_mutable ? "mut" : "const"} ${type(r.type)}`;
	}
	if ("slice" in t) return `[${type(t.slice)}]`;
	if ("array" in t) return `[${type(t.array.type)}; ${t.array.len}]`;
	if ("tuple" in t) return `(${t.tuple.map(type).join(", ")})`;
	if ("impl_trait" in t) return `impl ${bounds(t.impl_trait)}`;
	if ("dyn_trait" in t) {
		const names = t.dyn_trait.traits
			.map((b) => short(b.trait.path) + args(b.trait.args))
			.join(" + ");
		return `dyn ${names}`;
	}
	if ("qualified_path" in t) {
		const q = t.qualified_path;
		return `<${type(q.self_type)} as ${short(q.trait?.path ?? "")}>::${q.name}`;
	}
	if ("function_pointer" in t) {
		const f = t.function_pointer;
		return `fn(${f.sig.inputs.map(([, ty]) => type(ty)).join(", ")})${
			f.sig.output ? ` -> ${type(f.sig.output)}` : ""
		}`;
	}
	if ("infer" in t) return "_";
	// A shape this renderer has not met. Naming it beats printing a plausible
	// lie: the reader sees that something is missing, and so does whoever reads
	// the page next — and `check.ts` fails the build on it.
	return `/* unrendered: ${Object.keys(t as object).join("|")} */`;
}

function bounds(bs: unknown[] | undefined): string {
	if (!bs?.length) return "_";
	return bs
		.map((b) => {
			if (b && typeof b === "object" && "trait_bound" in b) {
				const tb = (b as { trait_bound: { trait: { path: string; args?: unknown } } })
					.trait_bound;
				return short(tb.trait.path) + args(tb.trait.args);
			}
			if (b && typeof b === "object" && "outlives" in b) {
				return String((b as { outlives: string }).outlives);
			}
			return "_";
		})
		.join(" + ");
}

/** `<T, U: Bound>` — the parameters only; where-clauses are left off. */
export function generics(g: Generics | undefined): string {
	const params = (g?.params ?? []).filter(
		(p) => !("lifetime" in (p.kind ?? {})) || true,
	);
	if (!params.length) return "";
	const rendered = params
		.map((p) => {
			const kind = p.kind ?? {};
			if ("lifetime" in kind) return p.name;
			if ("const" in kind) {
				return `const ${p.name}: ${type((kind.const as { type: RustType }).type)}`;
			}
			const b = (kind.type as { bounds?: unknown[] })?.bounds;
			return b?.length ? `${p.name}: ${bounds(b)}` : p.name;
		})
		.join(", ");
	return `<${rendered}>`;
}

/** `fn name(a: A, b: B) -> C`, with the qualifiers that change how it is called. */
export function fnSignature(
	name: string,
	sig: Sig,
	g: Generics | undefined,
	header: { is_const?: boolean; is_unsafe?: boolean; is_async?: boolean } = {},
): string {
	const qualifiers = [
		header.is_const ? "const" : "",
		header.is_async ? "async" : "",
		header.is_unsafe ? "unsafe" : "",
	]
		.filter(Boolean)
		.join(" ");
	const inputs = sig.inputs
		.map(([argName, argType]) =>
			argName === "self" ? selfArg(argType) : `${argName}: ${type(argType)}`,
		)
		.join(", ");
	const out = sig.output ? ` -> ${type(sig.output)}` : "";
	return `${qualifiers ? `${qualifiers} ` : ""}fn ${name}${generics(g)}(${inputs})${out}`;
}

/** `self`, `&self`, `&mut self` — printed as written rather than as its type. */
function selfArg(t: RustType): string {
	if (t && typeof t === "object" && "borrowed_ref" in t) {
		const r = t.borrowed_ref;
		return `&${r.lifetime ? `${r.lifetime} ` : ""}${r.is_mutable ? "mut " : ""}self`;
	}
	return "self";
}
