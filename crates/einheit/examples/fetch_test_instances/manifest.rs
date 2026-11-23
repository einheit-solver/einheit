//! The fixed, small manifest of instances the `einheit-lp` / `einheit` test suite needs from the
//! gitignored cache — a **fixture list**, not a benchmark suite (suite *membership* manifests
//! stay private; this is the opposite — the minimum set a specific named test reads).
//!
//! Every entry names the exact test(s) that read it so a future re-audit can tell what still
//! needs it. Sources are the public archives the instances have always come from: a GitHub
//! mirror of the classic Netlib LP set (already decoded from Netlib's packed `emps` format), the
//! Mészáros collection (still `emps`-packed after gunzip — [`crate::emps`] decodes it), and
//! MIPLIB 2017 (whose raw `.mps.gz` is used unmodified: `einheit-lp`'s simplex never reads
//! `col_type`, so an LP-only test gets the identical numbers whether or not integrality markers
//! are stripped first — stripping is a MIP-tooling nicety, not a numeric difference).

/// How to turn the downloaded bytes into the `.mps` text written to the cache.
#[derive(Clone, Copy)]
pub(crate) enum Transform {
    /// The download is already plain MPS.
    Plain,
    /// Gunzip the download.
    Gunzip,
    /// Gunzip, then decode the Netlib `emps` packed format.
    GunzipEmps,
    /// Decode the Netlib `emps` packed format directly (the download is not compressed — the
    /// shape of Netlib's `lp/infeas` set).
    Emps,
}

pub(crate) struct InstanceSpec {
    /// Human-readable name, for progress output only.
    pub name: &'static str,
    /// Destination path relative to the cache root.
    pub dest: &'static str,
    pub url: &'static str,
    /// sha256 of the bytes as downloaded (the compressed file, when compressed) — matches the
    /// convention the project's own research fetcher uses, so the two manifests stay cross-checkable by eye.
    pub sha256: &'static str,
    pub transform: Transform,
    /// Which test(s) this instance exists for.
    pub used_by: &'static str,
}

pub(crate) const INSTANCES: &[InstanceSpec] = &[
    // --- Netlib, extended broad-9 tier: refactor_behavior_identity.rs + presolve_drain_gate.rs
    InstanceSpec {
        name: "scfxm2",
        dest: "instances/scfxm2.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/scfxm2.mps",
        sha256: "06b9348c72e963b62bca7f0d48566d8472255b671266c7f84c878c5dd0c8af25",
        transform: Transform::Plain,
        used_by: "refactor_behavior_identity.rs (broad-9 MEDIUM tier)",
    },
    InstanceSpec {
        name: "sctap2",
        dest: "instances/sctap2.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/sctap2.mps",
        sha256: "1a0b1e57cbbe3e8b101b27531002709a25f122dbb533f8621fcaeb41bc7cabd3",
        transform: Transform::Plain,
        used_by: "refactor_behavior_identity.rs (broad-9 MEDIUM tier)",
    },
    InstanceSpec {
        name: "ganges",
        dest: "instances/ganges.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/ganges.mps",
        sha256: "a9f686e6ddd618b0d80a8231e0a08c73b3512a5df7a2869dce47b81472876e37",
        transform: Transform::Plain,
        used_by: "refactor_behavior_identity.rs (broad-9 MEDIUM tier); presolve_drain_gate.rs (drain_arms_diverge_in_order_but_agree_in_outcome)",
    },
    InstanceSpec {
        name: "czprob",
        dest: "instances/czprob.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/czprob.mps",
        sha256: "0fe601cb47e6af3d3b037ba5d142229ca0ab2b944e56085d45a1421140f029fe",
        transform: Transform::Plain,
        used_by: "refactor_behavior_identity.rs (broad-9 MEDIUM tier)",
    },
    InstanceSpec {
        name: "ship08l",
        dest: "instances/ship08l.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/ship08l.mps",
        sha256: "d19dbc8e416a777618b247fe0b52a3d06cc84568712de54dec93bc7094f991aa",
        transform: Transform::Plain,
        used_by: "refactor_behavior_identity.rs (broad-9 MEDIUM tier)",
    },
    // --- Netlib, large/ill-conditioned: cannot be synthesized (scale IS the mechanism) ---------
    InstanceSpec {
        name: "pilot87",
        dest: "netlib/pilot87.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/pilot87.mps",
        sha256: "88f84ca1ffae4a0b604cea5b6aa29dbe9512e9a32d4d6c70431d55fa14f25e01",
        transform: Transform::Plain,
        used_by: "farkas_certificate_gate.rs, dual_tolerance_reach_gate.rs, presolve_activity_cancellation_gate.rs, optimal_point_audit_gate.rs",
    },
    InstanceSpec {
        name: "sierra",
        dest: "netlib/sierra.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/sierra.mps",
        sha256: "c0ae5d1f31061ec8f7419107ec312ad63d90b4aa9b1ec4e360f796b295d95f0e",
        transform: Transform::Plain,
        used_by: "optimal_point_audit_gate.rs (sierra_reaches_the_published_optimum_on_a_feasible_point), implied_layer_certify_gate.rs (the_incident_cells_land_the_published_optimum_under_admit)",
    },
    InstanceSpec {
        name: "d2q06c",
        dest: "netlib/d2q06c.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/d2q06c.mps",
        sha256: "7e284eca79a87fe4b528a710e93a395a6e646f6df381ee131a38ace1fc1bf808",
        transform: Transform::Plain,
        used_by: "implied_layer_certify_gate.rs (the_incident_cells_land_the_published_optimum_under_admit)",
    },
    InstanceSpec {
        name: "maros-r7",
        dest: "instances/maros-r7.mps",
        url: "https://raw.githubusercontent.com/ozy4dm/lp-data-netlib/56257eea85b433ce6aa67d26156b36385318fd6f/mps_files/maros-r7.mps",
        sha256: "ecf03c549d6babb5118186fdcf03d405c1b751d36185b1f5110631cea1f38f1b",
        transform: Transform::Plain,
        used_by: "presolve_dominated_cols_gate.rs (maros_r7_reaches_the_fields_column_count_at_the_published_optimum), presolve_implied_free_per_side_gate.rs (maros_r7_per_side_reaches_the_fields_reduction_at_the_published_optimum)",
    },
    // --- Netlib infeasible set: emps-packed, uncompressed --------------------------------------
    InstanceSpec {
        name: "vol1",
        dest: "infeas/vol1.mps",
        url: "https://netlib.org/lp/infeas/vol1",
        sha256: "e395178f91b78c11a06c222eab8a91fbd240ebdcbd1143bd3a13b271e2228265",
        transform: Transform::Emps,
        used_by: "dual_small_pivot_gate.rs (vol1_declares_infeasible_without_the_repair_loop)",
    },
    InstanceSpec {
        name: "cplex2",
        dest: "infeas/cplex2.mps",
        url: "https://netlib.org/lp/infeas/cplex2",
        sha256: "9228a2861af534efa477901f106fb250fe7baa03dc5234f6c28408d4b73bab76",
        transform: Transform::Emps,
        used_by: "primal_phase1_stall_gate.rs (the_stalled_models_are_proved_infeasible_in_primal_phase_1)",
    },
    InstanceSpec {
        name: "klein2",
        dest: "infeas/klein2.mps",
        url: "https://netlib.org/lp/infeas/klein2",
        sha256: "5dfe71026e7d1ba330d0b4c3f1b2a693c9eeb640fda83946650ee4d3f8a91813",
        transform: Transform::Emps,
        used_by: "primal_phase1_stall_gate.rs (the_stalled_models_are_proved_infeasible_in_primal_phase_1)",
    },
    InstanceSpec {
        name: "klein3",
        dest: "infeas/klein3.mps",
        url: "https://netlib.org/lp/infeas/klein3",
        sha256: "bc129362b85072f59f5ae9f0b7c5c8cf0d00f536a013de2e776b4d6dddd67f84",
        transform: Transform::Emps,
        used_by: "primal_phase1_stall_gate.rs (the_stalled_models_are_proved_infeasible_in_primal_phase_1)",
    },
    // --- Meszaros: still emps-packed after gunzip, hence emps.rs ------------------------------
    // The smallest cell on which the merit-cutoff CHUZR list diverged from the sweep before its
    // weight-touch fix (3,146 → 3,154 pivots): a degenerate pivot moves no basic value, so the
    // fold notes nothing, while the edge-weight update still changes the touched rows' merits.
    InstanceSpec {
        name: "scagr7-2r-432",
        dest: "meszaros/stochlp/scagr7-2r-432.mps",
        url: "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/stochlp/scagr7-2r-432.gz",
        sha256: "274d1b071488c335768c3987a8ddd7323cc8774d452ee50b81e0c6f363b45bd4",
        transform: Transform::GunzipEmps,
        used_by: "chuzr_cutoff_list_gate.rs (MCL-5, the degenerate-pivot weight touch)",
    },
    // scsd8-2r-432 (Mészáros stochastic set; presolve on: 1,927 pivots). The lean
    // merit-cutoff list's gate MLL-5 pins the tie hole a release-build scan found: rows tied
    // at the cutoff that are compatible under positive edge must stay reachable — the lean
    // list's first build kept the lowest-index tied rows only and took 1,916 pivots here
    // against the list's 1,927 (atlanta-ip, sorrell3 and bab2 moved likewise).
    InstanceSpec {
        name: "scsd8-2r-432",
        dest: "meszaros/stochlp/scsd8-2r-432.mps",
        url: "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/stochlp/scsd8-2r-432.gz",
        sha256: "9d8c9414d1f6fa3a132ba90dc52f5451cdefc6c169ddbd15d67da6bfaec0199f",
        transform: Transform::GunzipEmps,
        used_by: "chuzr_list_lean_gate.rs (MLL-5, the tied compatible rows at the cutoff)",
    },
    InstanceSpec {
        name: "dano3mip",
        dest: "meszaros/misc/dano3mip.mps",
        url: "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/misc/dano3mip.gz",
        sha256: "5ab64f6ab3e7edf49ed8a84641b8fc577687c06ee4522a66930712afb1a0bf93",
        transform: Transform::GunzipEmps,
        used_by: "dual_infeasibility_repair_gate.rs, optimal_point_audit_gate.rs",
    },
    // Wrong signs below the tolerance on many boxed columns: the dual's optimum read 4.4e-6 above
    // the true one on delf000 until the exact final cleanup priced them out.
    InstanceSpec {
        name: "delf000",
        dest: "meszaros/misc/delf000.mps",
        url: "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/misc/delf000.gz",
        sha256: "7c5834da88dadf39c621873a63ca5940decda5cf0bd72ce14b5a65eaa16d711e",
        transform: Transform::GunzipEmps,
        used_by: "exact_cleanup_gate.rs (the_delf_models_reach_their_optimum_on_both_phase_1_paths)",
    },
    InstanceSpec {
        name: "delf002",
        dest: "meszaros/misc/delf002.mps",
        url: "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/misc/delf002.gz",
        sha256: "07b4fcd916cc8bcb9f6ae2311cb8a33b07145301d280c6739a35d4a4fef53536",
        transform: Transform::GunzipEmps,
        used_by: "exact_cleanup_gate.rs (the_delf_models_reach_their_optimum_on_both_phase_1_paths)",
    },
    // The infeasible 3000-doubleton chain whose exact decimal cancellation presolve once read
    // as a coefficient (a false Optimal). Small and deterministic: a sub-second solve.
    InstanceSpec {
        name: "iprob",
        dest: "meszaros/problematic/iprob.mps",
        url: "https://old.sztaki.hu/~meszaros/public_ftp/lptestset/problematic/iprob.gz",
        sha256: "0ca9bf89f9cb1018a21d9f537757998baf1d26690d98c53d2a71235ecba56e97",
        transform: Transform::GunzipEmps,
        used_by: "presolve_cancellation_scale_gate.rs (iprob_is_proved_infeasible_with_presolve_on)",
    },
    // --- MIPLIB: root relaxations. einheit-lp's simplex never reads col_type, so the raw MIP
    // MPS *is* the root LP relaxation the crash-safety gate needs — no dive/stripping step. -----
    InstanceSpec {
        name: "seymour",
        dest: "node-lp-work/seymour_root.mps",
        url: "https://miplib.zib.de/WebData/instances/seymour.mps.gz",
        sha256: "654f87c1a97da00ef6a894972463c99d08090c3912e99335c2c7062254b13285",
        transform: Transform::Gunzip,
        used_by: "crash_safety_gate.rs (crash_path_holds_the_optimum_on_the_large_node_lps); compound_route_gate.rs (the_five_increment_5_cells_route_as_measured)",
    },
    // leo1's root relaxation, whose row `R0000001` sums 72 terms of
    // magnitude up to 3.9e8 to an equality at 0 — the final audit's rounding-error floor is
    // exercised on the raw MIPLIB file exactly as on the yardstick's re-serialised root.
    InstanceSpec {
        name: "leo1",
        dest: "node-lp-work/leo1_root.mps",
        url: "https://miplib.zib.de/WebData/instances/leo1.mps.gz",
        sha256: "c35f75215199e1d80775756ccf47ee7d4b9d510dbf5d529484b442408a884c39",
        transform: Transform::Gunzip,
        used_by: "audit_roundoff_floor_gate.rs (leo1_warm_resolve_on_the_root_basis_is_optimal)",
    },
    // noswot, read as the MIP it is: one of its branch-and-bound nodes, warm-started from its
    // parent's basis, concludes on a point the final audit rejects, while the same node solved
    // cold is optimal. The einheit-mip node-retry test replays that node.
    InstanceSpec {
        name: "noswot",
        dest: "node-lp-work/noswot.mps",
        url: "https://miplib.zib.de/WebData/instances/noswot.mps.gz",
        sha256: "f4ac4805801d06bd12e7f67204101928413f7df27fa347bfca1c918e29bca86b",
        transform: Transform::Gunzip,
        used_by: "einheit-mip node_numerical_retry.rs (a_warm_node_that_fails_numerically_is_solved_cold); \
                  driver_solve.rs (a_time_limit_mid_search_returns_a_verified_incumbent_and_an_honest_bound)",
    },
    // gr4x6, a fixed-charge transportation MIP: node propagation once widened a flow's bound past
    // the value its rows force, the LP sat on the artificial vertex with the flow's indicator
    // integral within tolerance, and the incumbent check rejected the leaf. The einheit-mip
    // propagation test solves it with propagation on and checks the optimum.
    InstanceSpec {
        name: "gr4x6",
        dest: "node-lp-work/gr4x6.mps",
        url: "https://miplib.zib.de/WebData/instances/gr4x6.mps.gz",
        sha256: "ecb539938284a6453b8b94f47dfdd88d635e47cfd2977365f7246bb62ed562c7",
        transform: Transform::Gunzip,
        used_by: "einheit-mip propagation.rs (gr4x6_proves_its_optimum_with_propagation); einheit \
                  mip_cli.rs (the_detected_and_the_forced_mip_run_the_same_search)",
    },
    // The compound route's two `soft` acceptance cells. The route was measured on a re-serialised
    // root capture of each (the same relaxation written back out by the generator that produced
    // it); the raw MIPLIB file is the same model — identical rows, columns, nonzeros and bounds,
    // integrality markers aside — and the CLI's `lp` mode solves it as that relaxation.
    // The warm re-solve degenerate-node gate: a MIPLIB root whose branch-and-bound children are
    // massively dual degenerate; the gate warm-starts one from a stored parent basis.
    InstanceSpec {
        name: "satellites2-60-fs",
        dest: "node-lp-work/satellites2-60-fs_root.mps",
        url: "https://miplib.zib.de/WebData/instances/satellites2-60-fs.mps.gz",
        sha256: "d1d65fa77f37edcd567546c9472c7e528cf19eb85290bc90e115b0d54cd616ba",
        transform: Transform::Gunzip,
        used_by: "warm_resolve_degenerate_node_gate.rs (a_degenerate_warm_resolve_reaches_the_parent_optimum)",
    },
    InstanceSpec {
        name: "fastxgemm-n2r6s0t2",
        dest: "node-lp-work/fastxgemm-n2r6s0t2_root.mps",
        url: "https://miplib.zib.de/WebData/instances/fastxgemm-n2r6s0t2.mps.gz",
        sha256: "e034ce428ac1bf325a15ae70aeff8c548854635a781a27f8b80cbb9c0af06246",
        transform: Transform::Gunzip,
        used_by: "compound_route_gate.rs (the_five_increment_5_cells_route_as_measured)",
    },
    InstanceSpec {
        name: "CMS750_4",
        dest: "node-lp-work/CMS750_4_root.mps",
        url: "https://miplib.zib.de/WebData/instances/CMS750_4.mps.gz",
        sha256: "ccf626521fc2f6775c13d44e2b35ed577156b5931b5d4db2f4e2ec2ff44874f0",
        transform: Transform::Gunzip,
        used_by: "compound_route_gate.rs (the_five_increment_5_cells_route_as_measured)",
    },
    InstanceSpec {
        name: "uct-subprob",
        dest: "node-lp-work/uct-subprob_root.mps",
        url: "https://miplib.zib.de/WebData/instances/uct-subprob.mps.gz",
        sha256: "509d9d593796d1234e4f831bbab22c7f289e45a145b24c58e310c9d3faa23216",
        transform: Transform::Gunzip,
        used_by: "crash_safety_gate.rs (crash_path_holds_the_optimum_on_the_large_node_lps)",
    },
    // A root with duplicate columns: a warm child's primal cleanup, started from a stored parent
    // basis, alternated two identical columns on round-off reduced costs until the visited-basis
    // taboo broke the cycle.
    InstanceSpec {
        name: "neos-2987310-joes",
        dest: "node-lp-work/neos-2987310-joes_root.mps",
        url: "https://miplib.zib.de/WebData/instances/neos-2987310-joes.mps.gz",
        sha256: "2fad28c321635f9160677f7d094ede1c8a30808b61f798c8b236417e6a9b1036",
        transform: Transform::Gunzip,
        used_by: "primal_cleanup_cycle_gate.rs (a_cycling_primal_cleanup_concludes_at_the_node_optimum)",
    },
    // A tall root (57,791 rows by 5,100 columns) whose first branch-and-bound child the shipped
    // child solves in about 3,000 pivots while the small-basis form needs tens of thousands: the
    // route's race must give the losing form no more work than the winner's.
    InstanceSpec {
        name: "neos-1122047",
        dest: "node-lp-work/neos-1122047.mps",
        url: "https://miplib.zib.de/WebData/instances/neos-1122047.mps.gz",
        sha256: "c11a94d419ca24d5ae42c43c01d6a950211faa90cb1582996a3b4db6ecc5a1d8",
        transform: Transform::Gunzip,
        used_by: "race_by_work_gate.rs (the_losing_form_spends_no_more_than_the_winner_on_a_tall_root), dual_form_rebuild_gate.rs",
    },
    InstanceSpec {
        name: "csched007",
        dest: "thicket-stripped/csched007.mps",
        url: "https://miplib.zib.de/WebData/instances/csched007.mps.gz",
        sha256: "7d9ffe638f906498f432519c66db4570704070afdb88435a4bb75e5641f09973",
        transform: Transform::Gunzip,
        used_by: "phase1_adaptive_same_optimum_gate.rs (csched007_adaptive_identical_though_both_fall_back_scaled, csched007_adaptive_fires_earlier_unscaled)",
    },
];
