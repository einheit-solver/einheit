// @ts-check
import starlightPydocs, {
  createPydocsSidebarGroup,
} from 'starlight-pydocs';
import starlightRustdoc, {
  rustdocSidebarGroup,
} from './plugins/starlight-rustdoc/index.ts';

// The Python reference, a group of its own beside the Rust one in the API topic.
const pythonApiGroup = createPydocsSidebarGroup();
import { defineConfig } from 'astro/config';
import starlightSidebarTopics from 'starlight-sidebar-topics';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

/** The landing's copy glyph (the install card's copy button), as a CSS url for Expressive Code. */
const COPY_GLYPH = `url("data:image/svg+xml,${encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="black" stroke-width="1"><rect x="5.5" y="5.5" width="8" height="8"/><path d="M3.5 10.5h-1v-8h8v1"/></svg>',
)}")`;

/**
 * The sidebar, split into topics: the header shows one tab per topic, and the sidebar shows only the
 * current topic's tree. One sidebar holding every section had grown past what a reader can scan, and
 * it served four kinds of reader at once — someone starting out, someone using an interface, someone
 * reading how a solver works, and someone looking up an API.
 *
 * A page belongs to the topic whose tree lists it. The generated API pages are not listed until
 * their plugins fill the placeholders, so they are assigned to the API topic by path (the options
 * passed beside this list).
 */
const topics = [
  {
    id: 'start',
    label: 'Get started',
    link: '/start/overview/',
    items: [
          {
            label: 'Start here',
            items: [
              { label: 'What Einheit is', slug: 'start/overview' },
              { label: 'Quick start', slug: 'start/quickstart' },
              { label: 'How configuration works', slug: 'start/configuration' },
            ],
          },
          {
            label: 'Installation',
            items: [
              { label: 'Rust', slug: 'install/rust' },
              { label: 'Cargo features', slug: 'install/features' },
              { label: 'Python', slug: 'install/python' },
            ],
          },
          {
            // Between Installation and the CLI on purpose: a reader who has just installed einheit
            // may not yet have a model to point it at, and Modeling is the subsection that gets them
            // one. Each guide answers one question and links to the reference pages for the detail,
            // so the reference sections below stay the one place a fact is stated.
            label: 'Guides',
            items: [
              { label: 'All guides', slug: 'guides' },
              {
                label: 'Modeling',
                items: [
                  { label: 'Fundamentals', slug: 'guides/modeling' },
                  { label: 'Product mix', slug: 'guides/modeling/product-mix' },
                  { label: 'The diet problem', slug: 'guides/modeling/diet' },
                  { label: 'Transportation', slug: 'guides/modeling/transportation' },
                  { label: 'Blending', slug: 'guides/modeling/blending' },
                  {
                    label: 'Staff scheduling',
                    slug: 'guides/modeling/staff-scheduling',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Facility location',
                    slug: 'guides/modeling/facility-location',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Project selection',
                    slug: 'guides/modeling/project-selection',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Vehicle routing',
                    slug: 'guides/modeling/vehicle-routing',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'A virtual power plant',
                    slug: 'guides/modeling/virtual-power-plant',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Gate assignment',
                    slug: 'guides/modeling/gate-assignment',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Model with einheit.form',
                    slug: 'guides/modeling/einheit-form',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                ],
              },
              {
                label: 'Solving',
                items: [
                  { label: 'Set a time limit or a gap', slug: 'guides/solving/limits' },
                  { label: 'Why did my solve stop?', slug: 'guides/solving/why-did-my-solve-stop' },
                  { label: 'Re-solve an LP after changing it', slug: 'guides/solving/re-solve' },
                ],
              },
              {
                label: 'Logging and monitoring',
                items: [
                  { label: 'Produce custom logs', slug: 'guides/monitoring/custom-logs' },
                  { label: 'Stop a solve on your own condition', slug: 'guides/monitoring/stop-a-solve' },
                ],
              },
              {
                label: 'Extending the MILP search',
                items: [
                  {
                    label: 'Add a lazy constraint',
                    slug: 'guides/milp/lazy-constraints',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Add your own cutting planes',
                    slug: 'guides/milp/cutting-planes',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Plug in your own branching rule',
                    slug: 'guides/milp/branching-rule',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                  {
                    label: 'Feed the search your own solutions',
                    slug: 'guides/milp/heuristic',
                    badge: { text: 'preview', variant: 'caution' },
                  },
                ],
              },
              {
                label: 'Writing plugins',
                items: [
                  { label: 'Write, build and load your first plugin', slug: 'guides/plugins/first-plugin' },
                  { label: 'Give your plugin settings', slug: 'guides/plugins/settings' },
                  { label: 'Replace the LP solver with your own', slug: 'guides/plugins/lp-backend' },
                ],
              },
            ],
          },
    ],
  },
  {
    id: 'use',
    label: 'Use einheit',
    link: '/cli/',
    items: [
          {
            label: 'Command line',
            items: [
              { label: 'The einheit command', slug: 'cli' },
              { label: 'einheit lp', slug: 'cli/lp' },
              {
                label: 'einheit mip',
                slug: 'cli/mip',
                badge: { text: 'preview', variant: 'caution' },
              },
              { label: 'Output & statistics', slug: 'cli/output' },
              { label: 'Solver settings', slug: 'cli/config' },
              { label: 'Option and setting reference', slug: 'cli/reference' },
            ],
          },
          {
            label: 'Rust library',
            items: [
              { label: 'Overview', slug: 'library/embedding' },
              { label: 'Entry points', slug: 'library/entry-points' },
              { label: 'Building a model', slug: 'library/model' },
              { label: 'Reading a Solution', slug: 'library/solution' },
              { label: 'good_lp backend', slug: 'library/good-lp' },
              {
                label: 'MILP from Rust',
                slug: 'library/mip',
                badge: { text: 'preview', variant: 'caution' },
              },
            ],
          },
          {
            label: 'Python bindings',
            items: [
              { label: 'Overview', slug: 'python' },
              { label: 'Native API', slug: 'python/native-api' },
              {
                label: 'MILP from Python',
                slug: 'python/mip',
                badge: { text: 'preview', variant: 'caution' },
              },
              { label: 'PuLP backend', slug: 'python/pulp' },
              { label: 'Pyomo backend', slug: 'python/pyomo' },
            ],
          },
          {
            label: 'Input formats',
            items: [
              { label: 'MPS', slug: 'formats/mps' },
              { label: 'CPLEX LP', slug: 'formats/lp' },
            ],
          },
          {
            label: 'Reference',
            items: [
              { label: 'Environment variables', slug: 'reference/env' },
              { label: 'Glossary', slug: 'reference/glossary' },
            ],
          },
    ],
  },
  {
    id: 'solvers',
    label: 'Solvers',
    link: '/lp/',
    items: [
          {
            label: 'einheit-lp',
            items: [
              { label: 'The LP solver', slug: 'lp' },
              { label: 'Every option at a glance', slug: 'lp/options' },
              {
                label: 'Dual simplex',
                collapsed: true,
                items: [
                  { label: 'Dual simplex', slug: 'lp/dual-simplex' },
                  { label: 'Steepest-edge pricing', slug: 'lp/dual-simplex/dse' },
                  { label: 'Phase 1', slug: 'lp/dual-simplex/phase-1' },
                  { label: 'Ratio test', slug: 'lp/dual-simplex/ratio-test' },
                  { label: 'Positive edge', slug: 'lp/dual-simplex/positive-edge' },
                  { label: 'Cost perturbation', slug: 'lp/dual-simplex/perturbation' },
                ],
              },
              {
                label: 'Primal simplex',
                collapsed: true,
                items: [
                  { label: 'Primal simplex', slug: 'lp/primal-simplex' },
                  { label: 'Pricing', slug: 'lp/primal-simplex/pricing' },
                  { label: 'Ratio test', slug: 'lp/primal-simplex/ratio-test' },
                ],
              },
              {
                label: 'Interior-point method',
                collapsed: true,
                items: [
                  { label: 'Interior-point method', slug: 'lp/interior-point' },
                  { label: 'Predictor-corrector iterations', slug: 'lp/interior-point/iterations' },
                  { label: 'Linear systems', slug: 'lp/interior-point/linear-systems' },
                  { label: 'Cholesky factorization', slug: 'lp/interior-point/factorization' },
                  { label: 'Crossover', slug: 'lp/interior-point/crossover' },
                  { label: 'Termination and fallback', slug: 'lp/interior-point/fallback' },
                ],
              },
              {
                label: 'Factorization',
                collapsed: true,
                items: [
                  { label: 'Factorization', slug: 'lp/factorization' },
                  { label: 'Pivot search', slug: 'lp/factorization/pivot-search' },
                  { label: 'Rebuild triggers', slug: 'lp/factorization/rebuild' },
                  { label: 'Updates', slug: 'lp/factorization/updates' },
                  { label: 'Triangular solves', slug: 'lp/factorization/solves' },
                ],
              },
              {
                label: 'Presolve',
                collapsed: true,
                items: [
                  { label: 'Presolve', slug: 'lp/presolve' },
                  { label: 'Fill discipline', slug: 'lp/presolve/fill' },
                  { label: 'Aggregator controls', slug: 'lp/presolve/aggregator' },
                  { label: 'The footprint', slug: 'lp/presolve/footprint' },
                ],
              },
              { label: 'Scaling', slug: 'lp/scaling' },
              { label: 'Start bases & method routing', slug: 'lp/routing' },
              { label: 'Limits & tolerances', slug: 'lp/limits' },
              { label: 'Adaptive routes', slug: 'lp/adaptive' },
              { label: 'Debug seams', slug: 'lp/debug' },
            ],
          },
          {
            // The solver, laid out like einheit-lp: an overview, the options at a glance, then a
            // sub-group per component whose leaves are approach pages in one shape (mechanism, when
            // it matters, options, CLI/Rust/Python examples, references). Its interfaces live in
            // their own groups (Command line, Rust library, Python bindings), each badged there. A
            // preview: every page carries a caution aside saying so, and the group's badge says it
            // in the sidebar.
            label: 'einheit-mip',
            badge: { text: 'preview', variant: 'caution' },
            items: [
              { label: 'The MILP solver', slug: 'milp' },
              { label: 'Every option at a glance', slug: 'milp/options' },
              {
                label: 'Presolve',
                collapsed: true,
                items: [
                  { label: 'Presolve', slug: 'milp/presolve' },
                  { label: 'Parity check', slug: 'milp/presolve/parity' },
                  { label: 'Symmetry handling', slug: 'milp/presolve/symmetry' },
                ],
              },
              {
                label: 'Propagation & probing',
                collapsed: true,
                items: [
                  { label: 'Domain propagation', slug: 'milp/propagation' },
                  { label: 'Probing', slug: 'milp/propagation/probing' },
                ],
              },
              {
                label: 'Cutting planes',
                collapsed: true,
                items: [
                  { label: 'Cutting planes', slug: 'milp/cuts' },
                  { label: 'c-MIR', slug: 'milp/cuts/cmir' },
                  { label: 'Aggregation', slug: 'milp/cuts/aggregation' },
                  { label: 'Gomory mixed-integer', slug: 'milp/cuts/gmi' },
                  { label: 'Clique', slug: 'milp/cuts/clique' },
                  { label: 'Zero-half', slug: 'milp/cuts/zero-half' },
                  { label: 'Indicator', slug: 'milp/cuts/indicator' },
                ],
              },
              {
                label: 'Branching',
                collapsed: true,
                items: [
                  { label: 'Branching', slug: 'milp/branching' },
                  { label: 'Most-fractional', slug: 'milp/branching/most-fractional' },
                  { label: 'Pseudocost', slug: 'milp/branching/pseudocost' },
                  { label: 'Reliability', slug: 'milp/branching/reliability' },
                ],
              },
              {
                label: 'Primal heuristics',
                collapsed: true,
                items: [
                  { label: 'Primal heuristics', slug: 'milp/heuristics' },
                  { label: 'Fix-and-propagate', slug: 'milp/heuristics/fix-and-propagate' },
                  { label: 'Feasibility pump', slug: 'milp/heuristics/feasibility-pump' },
                  { label: 'Rounding dive', slug: 'milp/heuristics/rounding-dive' },
                  { label: 'Sub-MIP', slug: 'milp/heuristics/sub-mip' },
                ],
              },
              {
                label: 'Search & racing',
                collapsed: true,
                items: [
                  { label: 'Search & racing', slug: 'milp/search' },
                  { label: 'Node LPs', slug: 'milp/search/node-lps' },
                  { label: 'Reduced-cost fixing', slug: 'milp/search/reduced-cost-fixing' },
                  { label: 'Restarts', slug: 'milp/search/restarts' },
                  { label: 'Conflict analysis', slug: 'milp/search/conflict-analysis' },
                ],
              },
              { label: 'Limits, gap & tolerances', slug: 'milp/limits' },
              // The page lives in the Plugins section; this entry links to it.
            ],
          },
    ],
  },
  {
    id: 'plugins',
    label: 'Plugins',
    link: '/plugins/',
    items: [
          {
            // Everything about plugins: the kinds, using them, and writing them in each language.
            // Each kind's page carries its examples in every language that has one.
            label: 'Plugins',
            items: [
              { label: 'Plugins', slug: 'plugins' },
              { label: 'Examples', slug: 'plugins/examples' },
              {
                label: 'Kinds',
                items: [
                  { label: 'LP backend', slug: 'plugins/kinds/lp-backend' },
                  { label: 'Dual pricer', slug: 'plugins/kinds/dual-pricer' },
                  { label: 'Primal pricer', slug: 'plugins/kinds/primal-pricer' },
                  { label: 'Ratio test', slug: 'plugins/kinds/ratio-test' },
                  { label: 'Observer', slug: 'plugins/kinds/observer' },
                  { label: 'Controller', slug: 'plugins/kinds/controller' },
                  { label: 'MIP plugins', slug: 'plugins/mip' },
                  { label: 'Brancher', slug: 'plugins/kinds/brancher' },
                  { label: 'Primal heuristic', slug: 'plugins/kinds/heuristic' },
                  { label: 'Cut separator', slug: 'plugins/kinds/separator' },
                  { label: 'Lazy-constraint check', slug: 'plugins/kinds/lazy' },
                ],
              },
              {
                label: 'Using plugins',
                items: [
                  { label: 'Loading plugins', slug: 'plugins/loading' },
                  { label: 'Selecting plugins', slug: 'plugins/selecting' },
                  { label: 'Plugin settings', slug: 'plugins/settings' },
                  { label: 'Plugins in Python', slug: 'plugins/python' },
                  { label: 'Callbacks in a Rust program', slug: 'plugins/callbacks' },
                ],
              },
              {
                label: 'Writing plugins',
                items: [
                  { label: 'In Rust', slug: 'plugins/writing' },
                  { label: 'In C', slug: 'plugins/c' },
                  { label: 'In C++', slug: 'plugins/cpp' },
                  { label: 'Building and packaging', slug: 'plugins/building' },
                  { label: 'Distributing a plugin', slug: 'plugins/distributing' },
                  { label: 'The plugin ABI', slug: 'plugins/abi' },
                ],
              },
            ],
          },
    ],
  },
  {
    id: 'api',
    label: 'API',
    link: '/api/rust/',
    // Filled by starlight-rustdoc and starlight-pydocs with the module trees. Placeholders rather
    // than hand-written lists because the trees are derived from the code on every build, and a
    // list maintained here would be a second copy of them that nothing checks.
    items: [rustdocSidebarGroup, pythonApiGroup],
  },
  {
    // A tab of its own rather than an entry under Reference, so a reader looking for what changed
    // finds it from every page's header. One page, generated at each release from the fragments
    // in changelog.d/; its table of contents lists the versions.
    id: 'releases',
    label: 'Release notes',
    link: '/release-notes/',
    items: [{ label: 'Release notes', slug: 'release-notes' }],
  },
];

/**
 * Einheit's outward-facing documentation site.
 *
 * Two halves ship together under one origin:
 *  - this Starlight site (the guides + the configuration reference), built to `dist/`;
 *  - the autogenerated **rustdoc** API reference, copied into `public/api/` by `just docs`
 *    before the build (and staged as-is by `just docs-dev`) so Astro emits it verbatim at
 *    `/api/`. It is build output — gitignored, never committed (see docs/.gitignore).
 *
 * The site is served from the ROOT of its own hostname, so there is deliberately no `base` path.
 * An earlier GitHub Pages target needed `base: '/einheit'`, because a project page is served
 * under /<repo>/; serving from a dedicated hostname removes that prefix, and removing it is what
 * makes the dev server, the preview server and production agree on one set of URLs.
 *
 * In-page links are therefore root-relative — `/lp/`, never `/einheit/lp/`.
 *
 * `site` is the canonical origin, and it is load-bearing rather than cosmetic: Starlight's
 * canonical link tags, `Astro.site`, and the sitemap all read it. Starlight bundles
 * `@astrojs/sitemap`, so every build emits `sitemap-index.xml` listing every page — with a wrong
 * `site` that sitemap advertises the wrong host, and nothing fails to build. It must match the
 * hostname the site is actually served from.
 */
export default defineConfig({
  site: 'https://docs.einheit.tech',
  trailingSlash: 'always',
  /**
   * Pages that moved. Each old URL is built as a page that sends the reader to the new one, so a
   * link to it from outside the site keeps working: the crate READMEs on crates.io link the old
   * MIP plugin page, and published crate versions cannot be edited. The MILP interface pages moved
   * from the einheit-mip group into the interface groups; the MILP settings page was split between
   * Solver settings, `einheit mip` and the options overview.
   */
  redirects: {
    '/milp/plugins/': '/plugins/mip/',
    '/python/plugins/': '/plugins/python/',
    '/milp/cli/': '/cli/mip/',
    '/milp/rust/': '/library/mip/',
    '/milp/python/': '/python/mip/',
    '/milp/settings/': '/milp/options/',
    '/modeling/': '/guides/modeling/',
    '/modeling/product-mix/': '/guides/modeling/product-mix/',
    '/modeling/diet/': '/guides/modeling/diet/',
    '/modeling/transportation/': '/guides/modeling/transportation/',
    '/modeling/blending/': '/guides/modeling/blending/',
    // The release notes page started under Reference; the 0.4.0 to 0.7.0 GitHub releases linked it there.
    '/reference/release-notes/': '/release-notes/',
  },
  /**
   * Math is written as LaTeX and rendered to HTML at BUILD time by KaTeX. No
   * script runs in the reader's browser, so the canonical form is as static as
   * the paragraph beside it and costs nothing to display.
   *
   * KaTeX's own fonts come from the package in `node_modules`, which is
   * gitignored — the mirrored `docs/**` glob gains no binaries from this.
   */
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  /**
   * The Modeling guides render their examples straight out of the example files the crates
   * ship -- `?raw` imports of `crates/einheit-py/examples/` and
   * `crates/einheit/examples/`, rather than fenced copies of them. That is the whole
   * point of those pages: the snippet on the page is the file that was executed, so it cannot
   * drift from code nobody re-ran.
   *
   * Those files sit outside `docs/`, which is this Vite project's root, and the DEV SERVER
   * refuses to serve a file above its root unless the path is allow-listed. `astro build` reads
   * them regardless -- Rollup resolves the import as an ordinary module -- so without this the
   * production build is fine and only `just docs-dev` fails, which is the worse way round to
   * find out.
   */
  vite: {
    server: {
      fs: {
        allow: ['..'],
      },
    },
  },
  integrations: [
    starlight({
      plugins: [
        // FIRST: it turns the topics into the sidebar, and the two API plugins below fill their
        // placeholders in that sidebar. In the other order they find no placeholder and fail.
        starlightSidebarTopics(topics, { topics: { api: ['/api/**'] } }),
        // The Python half. Griffe reads the package's source — the .pyi stub for
        // the compiled extension included — so nothing has to be built or
        // importable for the reference to exist.
        starlightPydocs({
          packages: [
            {
              name: 'einheit',
              base: 'api/python',
              label: 'Python API',
              search: ['../crates/einheit-py/python'],
              // Collapsed, like the Rust reference beside it: a reader opens the language they came for.
              sidebar: { group: pythonApiGroup, collapsed: true },
            },
          ],
        }),
        starlightRustdoc({
          root: 'einheit',
          base: 'api/rust',
          label: 'Rust API',
          collapsed: true,
          // One page tree per module of the `einheit` crate: `einheit::model`, `einheit::lp`,
          // `einheit::mip` and `einheit::plugin`, each walked from its module in one JSON. The
          // modules share one id space, so the first to publish a type is where it is rendered and
          // the rest link to it: `model` goes first because `lp` re-exports its `Lp`.
          crates: [
            { name: 'model', json: '../target/rustdoc-json/einheit.json', module: 'model' },
            { name: 'lp', json: '../target/rustdoc-json/einheit.json', module: 'lp' },
            { name: 'mip', json: '../target/rustdoc-json/einheit.json', module: 'mip' },
            { name: 'plugin', json: '../target/rustdoc-json/einheit.json', module: 'plugin' },
          ],
        }),
      ],
      title: 'einheit',
      description:
        'einheit — a linear and mixed-integer programming solver written in Rust. Guides for the CLI, the Rust library, the MILP solver (a preview), the Python bindings, and the complete configuration reference.',
      tagline: 'A linear and mixed-integer programming solver written in Rust.',
      logo: {
        light: './src/assets/logo-light.svg',
        dark: './src/assets/logo-dark.svg',
        replacesTitle: false,
      },
      favicon: '/favicon.svg',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/einheit-solver/einheit',
        },
      ],
      editLink: {
        baseUrl: 'https://github.com/einheit-solver/einheit/edit/main/docs/',
      },
      lastUpdated: true,
      // KaTeX's stylesheet FIRST, so the site's own rules win where they overlap
      // (the math inherits the page's ink and the mono face rather than KaTeX's).
      customCss: ['katex/dist/katex.min.css', './src/styles/custom.css'],
      components: {
        // Light is the default, and the picker offers Light/Dark only — no OS-following "Auto".
        // BOTH overrides are required: the picker re-resolves the theme after hydration, so
        // changing the provider alone is silently undone. See each file for the detail.
        ThemeProvider: './src/components/ThemeProvider.astro',
        ThemeSelect: './src/components/ThemeSelect.astro',
        // The topics as tabs in the header, the way the landing lists its pages.
        Header: './src/components/Header.astro',
      },
      // One code theme per site theme; the site opens on light (see ThemeProvider.astro).
      expressiveCode: {
        themes: ['github-dark-default', 'github-light'],
        styleOverrides: {
          borderRadius: '0.5rem',
          codeFontFamily: 'var(--ein-font-mono)',
          frames: {
            shadowColor: 'transparent',
            // The landing's copy glyph: two hairline squares. Expressive Code draws the icon as a
            // mask, so only its shape counts and the theme supplies the colour.
            copyIcon: COPY_GLYPH,
          },
        },
      },
      tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
    }),
  ],
});
