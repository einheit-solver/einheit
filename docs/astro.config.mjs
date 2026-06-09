// @ts-check
import { defineConfig } from "astro/config";
import starlight from "@astrojs/starlight";

// Outward-facing user docs for Einheit (the racing MIP solver) and its LP engine `einheit::lp`.
// Guides live in src/content/docs/**; the rustdoc API reference is built separately
// (`cargo doc --no-deps -p einheit`) and assembled into the published site under /api/ by
// `just docs` — linked from the sidebar as "API reference (rustdoc)".
export default defineConfig({
  site: "https://dniskk.github.io",
  base: "/einheit",
  trailingSlash: "ignore",
  integrations: [
    starlight({
      title: "Einheit",
      description:
        "Einheit — a racing mixed-integer programming solver. Docs for the CLI, the einheit::lp library, and the MPS input it reads.",
      tagline: "A racing MIP solver.",
      social: [
        {
          icon: "github",
          label: "GitHub",
          href: "https://github.com/Dniskk/einheit",
        },
      ],
      // Dark-first: ship both, default the user to dark.
      // (Starlight respects the OS preference too; this sets our intent.)
      customCss: ["./src/styles/theme.css"],
      editLink: {
        baseUrl: "https://github.com/Dniskk/einheit/edit/main/docs/",
      },
      sidebar: [
        {
          label: "Guides",
          items: [
            { label: "Introduction", slug: "introduction" },
            { label: "Install & CLI usage", slug: "install-and-cli" },
            { label: "Library API", slug: "library-api" },
            { label: "Input format (MPS)", slug: "input-format" },
            { label: "Limitations & roadmap", slug: "limitations-and-roadmap" },
          ],
        },
        {
          label: "Reference",
          items: [
            // The rustdoc is assembled under <site>/api/ by `just docs`; this links into it.
            // Use the directory form (trailing slash) so the host serves index.html — Astro
            // rewrites a `…/index.html` link to an extensionless path that 404s on a static host.
            {
              label: "API reference (rustdoc)",
              link: "/api/einheit/",
              attrs: { target: "_self" },
              badge: { text: "rustdoc", variant: "note" },
            },
          ],
        },
      ],
    }),
  ],
});
