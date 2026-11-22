//! The **`Basis` trait implementation** for `SparseLu`  — the public seam (ADR
//! ADR 0002 (Pluggable strategies)) the simplex driver dispatches through: `refactorize`,
//! `ftran`/`btran` (+ their hyper-sparse variants), the per-pivot `update` (Forrest–Tomlin),
//! `dependent_pivots`, and the eta-budget / refactorize-trigger accessors. Thin wiring over the
//! internal methods carved into the sibling modules (`factorize`, `solve`, `ft_update`), which
//! are `pub(super)`. Move-only, byte-identical.

use super::*;

impl Basis for SparseLu {
    fn hyper_cancels(&self) -> u64 {
        self.hyper_cancels.get()
    }

    fn hyper_triangle_dense_legs(&self) -> u64 {
        self.hyper_triangle_dense_legs.get()
    }

    fn solve_mark_walk_emits(&self) -> u64 {
        self.solve_mark_walk_emits.get()
    }

    fn invert_single_pass_inverts(&self) -> u64 {
        self.kernel.single_pass_inverts()
    }

    fn dense_solve_lean_solves(&self) -> u64 {
        self.dense_solve_lean_solves.get()
    }

    fn dense_solve_seeded_solves(&self) -> u64 {
        self.dense_solve_seeded_solves.get()
    }

    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool {
        // Measurement only: the matched-basis dump, armed by `EINHEIT_BASIS_DUMP`.
        #[cfg(feature = "iter-profile")]
        super::basis_dump::maybe_dump(cols);
        // a rebuild the driver asked for on drift is answered by this one.
        self.drift_rebuild.set(false);
        // exact-retry: factor with the configured Markowitz search; if a **capped** search reports
        // singular, retry once with **exact** search before believing it — a false singular from the
        // cap's worse pivot order (fill/cancellation to numerical zero) factors fine under exact (the
        // basis has full rank). Exact mode singular is a genuine singular basis (no retry).
        if self.factorize_with(cols, self.search_limit) {
            return true;
        }
        if self.search_limit.is_some() {
            self.exact_retries += 1;
            return self.factorize_with(cols, None);
        }
        false
    }

    fn dependent_pivots(
        &self,
        cols: &dyn BasisColumns,
        deadline: Option<std::time::Instant>,
    ) -> Option<Vec<(usize, usize)>> {
        self.dependent_pivots_impl(cols, deadline)
    }

    fn escalate_pivot_threshold_hint(&self) -> f64 {
        self.escalate_pivot_threshold()
    }

    fn set_dse_recompute_batched_hint(&self, batched: bool) {
        // the instance-adaptive DSE-recompute seam — same Cell the CLI's explicit
        // `lp.simplex.method.dual.pricing.steepest.recompute` setter writes.
        self.set_dse_recompute_batched(batched);
    }

    fn set_refactor_clock_hint(&self, alpha: Option<f64>) {
        // the instance-adaptive refactorize-clock seam — same Cell the chainable
        // `refactor_clock` / `refactor_clock_off` builders and the CLI's `lp.simplex.factorization.rebuild.fill_clock` write.
        self.set_refactor_clock_alpha(alpha);
    }

    fn ftran(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        // The FT row etas live *inside* the step-space LU solve (`B = Pᵀ L R U`), so the LU pass is
        // the whole of FTRAN. The append scheme swaps in its sequence-order sibling.
        match self.ft_scheme {
            FtScheme::Carry => self.lu_ftran(rhs, out),
            FtScheme::Append => self.ap_lu_ftran(rhs, out),
            FtScheme::Packed => self.pk_lu_ftran(rhs, out),
        }
    }

    fn ftran_seeded(&self, seeds: &mut dyn Iterator<Item = (u32, f64)>, out: &mut [f64]) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        if matches!(self.ft_scheme, FtScheme::Packed) && self.dense_solve_lean.get() {
            self.pk_lu_ftran_lean_from(super::packed::LeanSeed::Sparse(seeds), out);
            return;
        }
        // Another scheme or the non-lean solve: scatter into the support-clean seed scratch,
        // run the dense solve, and zero the touched positions again.
        let mut scratch = self.seed_work.borrow_mut();
        if scratch.len() < self.m {
            scratch.resize(self.m, 0.0);
        }
        let mut touched = self.seed_touched.borrow_mut();
        touched.clear();
        for (row, v) in seeds {
            scratch[row as usize] = v;
            touched.push(row);
        }
        self.ftran(&scratch, out);
        for &row in touched.iter() {
            scratch[row as usize] = 0.0;
        }
    }

    fn btran(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(self.factorized, "BTRAN against an unfactorized basis");
        // `(B⁻¹)ᵀ = Pᵀ L⁻ᵀ R⁻ᵀ U⁻ᵀ` — the FT row etas are applied inside the transposed LU solve.
        match self.ft_scheme {
            FtScheme::Carry => self.lu_btran(rhs, out),
            FtScheme::Append => self.ap_lu_btran(rhs, out),
            FtScheme::Packed => self.pk_lu_btran(rhs, out),
        }
    }

    fn ftran_sparse(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // Adaptive switch (hyper-sparsity): a dense-ish RHS gives a dense-ish result, where the
        // `0..m` sweep beats the reachability bookkeeping — take the dense path and read the support
        // out. A sparse RHS (the Devex `e_row` case) takes the Gilbert–Peierls path. The threshold
        // lives here so the caller never has to choose. (Phase 1 keys the switch off the *input*
        // density; the Phase-2 refinement is HiGHS's running *result*-density estimate.)
        //
        // The sparse path is FT-aware: the LU reachability solve gathers through `u_perm`
        // and applies the row etas in the same order as the dense path, so an active eta chain no
        // longer forces the dense fallback (it used to — ~99.7% of Devex pivot-row BTRANs ran
        // dense). Chained solves are additionally gated on the *result*-density estimator: a long
        // chain can blow a 1-nnz RHS up to a dense result, where reachability + sorting cost more
        // than the dense sweep (measured ×1.32 SGM ungated).
        //
        // With the hyper-sparse cancel armed (`hyper_cancel`) the chain gate is dropped: every
        // input-sparse call attempts the reachability pass under a budget and falls back to the
        // dense sweep the moment its closure turns out dense, so the class estimate no longer
        // decides for a call it cannot see. On a bimodal cell (loue: half the τ results under 5 %
        // of `m`, the other half above 30 %) the estimate parked over the bar and routed 2471 of
        // the 3957 dense-routed solves dense on results the sparse path handles at a tenth of the
        // cost.
        let predicted_dense = self.hyper_cancel.get().is_none()
            && self.hyper_triangle.get().is_none()
            && !self.ft_etas.is_empty()
            && self.ftran_density.get() > self.hyper_ftran;
        if predicted_dense || !rhs.is_sparse(self.hyper_ftran) {
            self.ftran_dense_fallback(rhs, out, &self.ftran_density);
            #[cfg(feature = "ftran-profile")]
            self.ftran_profile
                .borrow_mut()
                .record(out.support_len(), m, true, self.hyper_ftran);
            return;
        }
        let Some(support_len) = self.ftran_sparse_core(rhs, out) else {
            // the cancel: `out` is clear again; the dense sweep on the original right-hand side.
            self.hyper_cancels.set(self.hyper_cancels.get() + 1);
            self.ftran_dense_fallback(rhs, out, &self.ftran_density);
            #[cfg(feature = "ftran-profile")]
            self.ftran_profile
                .borrow_mut()
                .record(out.support_len(), m, true, self.hyper_ftran);
            return;
        };
        self.sparse_ftran_hits.set(self.sparse_ftran_hits.get() + 1);
        Self::observe_density(&self.ftran_density, support_len, m);
        #[cfg(feature = "ftran-profile")]
        {
            let numeric = out.values.iter().filter(|v| v.abs() > 1e-12).count();
            self.sp_struct_sum
                .set(self.sp_struct_sum.get() + support_len as u64);
            self.sp_numeric_sum
                .set(self.sp_numeric_sum.get() + numeric as u64);
            let bar = (0.05 * m as f64) as usize;
            if support_len > bar {
                self.sp_struct_over_bar
                    .set(self.sp_struct_over_bar.get() + 1);
                if numeric <= bar {
                    self.sp_numeric_under_bar
                        .set(self.sp_numeric_under_bar.get() + 1);
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.ftran_profile
            .borrow_mut()
            .record(support_len, m, false, self.hyper_ftran);
    }

    /// [`ftran_sparse`](Self::ftran_sparse) for a consumer that reads the result densely: the
    /// same routing, and when the dense path runs under the lean dense seam the result is
    /// written into `out.values` whole and dense-marked (its support counted, entries under the
    /// sparse zero tolerance zeroed as a listing pass would have left them) instead of listed.
    fn ftran_sparse_dense_ok(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // Adaptive switch (hyper-sparsity): a dense-ish RHS gives a dense-ish result, where the
        // `0..m` sweep beats the reachability bookkeeping — take the dense path and read the support
        // out. A sparse RHS (the Devex `e_row` case) takes the Gilbert–Peierls path. The threshold
        // lives here so the caller never has to choose. (Phase 1 keys the switch off the *input*
        // density; the Phase-2 refinement is HiGHS's running *result*-density estimate.)
        //
        // The sparse path is FT-aware: the LU reachability solve gathers through `u_perm`
        // and applies the row etas in the same order as the dense path, so an active eta chain no
        // longer forces the dense fallback (it used to — ~99.7% of Devex pivot-row BTRANs ran
        // dense). Chained solves are additionally gated on the *result*-density estimator: a long
        // chain can blow a 1-nnz RHS up to a dense result, where reachability + sorting cost more
        // than the dense sweep (measured ×1.32 SGM ungated).
        //
        // With the hyper-sparse cancel armed (`hyper_cancel`) the chain gate is dropped: every
        // input-sparse call attempts the reachability pass under a budget and falls back to the
        // dense sweep the moment its closure turns out dense, so the class estimate no longer
        // decides for a call it cannot see. On a bimodal cell (loue: half the τ results under 5 %
        // of `m`, the other half above 30 %) the estimate parked over the bar and routed 2471 of
        // the 3957 dense-routed solves dense on results the sparse path handles at a tenth of the
        // cost.
        let predicted_dense = self.hyper_cancel.get().is_none()
            && self.hyper_triangle.get().is_none()
            && !self.ft_etas.is_empty()
            && self.ftran_density.get() > self.hyper_ftran;
        if predicted_dense || !rhs.is_sparse(self.hyper_ftran) {
            self.ftran_dense_fallback_marked(rhs, out, &self.ftran_density);
            #[cfg(feature = "ftran-profile")]
            self.ftran_profile
                .borrow_mut()
                .record(out.support_len(), m, true, self.hyper_ftran);
            return;
        }
        let Some(support_len) = self.ftran_sparse_core(rhs, out) else {
            // the cancel: `out` is clear again; the dense sweep on the original right-hand side.
            self.hyper_cancels.set(self.hyper_cancels.get() + 1);
            self.ftran_dense_fallback_marked(rhs, out, &self.ftran_density);
            #[cfg(feature = "ftran-profile")]
            self.ftran_profile
                .borrow_mut()
                .record(out.support_len(), m, true, self.hyper_ftran);
            return;
        };
        self.sparse_ftran_hits.set(self.sparse_ftran_hits.get() + 1);
        Self::observe_density(&self.ftran_density, support_len, m);
        #[cfg(feature = "ftran-profile")]
        {
            let numeric = out.values.iter().filter(|v| v.abs() > 1e-12).count();
            self.sp_struct_sum
                .set(self.sp_struct_sum.get() + support_len as u64);
            self.sp_numeric_sum
                .set(self.sp_numeric_sum.get() + numeric as u64);
            let bar = (0.05 * m as f64) as usize;
            if support_len > bar {
                self.sp_struct_over_bar
                    .set(self.sp_struct_over_bar.get() + 1);
                if numeric <= bar {
                    self.sp_numeric_under_bar
                        .set(self.sp_numeric_under_bar.get() + 1);
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.ftran_profile
            .borrow_mut()
            .record(support_len, m, false, self.hyper_ftran);
    }

    fn ftran_sparse_col(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // per-class routing (the same per-class density estimate HiGHS keeps): the entering-column class is
        // routed on its OWN result-density estimate — never the τ-class EWMA (class mixing is the
        // measured misroute mechanism) — through the two-signal gate the offline simulation chose:
        // a strict per-call input-density gate (`K_HYPER_COL_INPUT`, the same gate HiGHS applies)
        // AND a permissive class ceiling (`K_HYPER_COL_CLASS`, the same class-EWMA gate HiGHS applies).
        // Unlike the τ router, `predicted_dense` is not conditioned on a live FT chain: the strict
        // input gate already bounds the no-chain case, and the class EWMA parks the path whenever
        // col results run dense — the per-call density gate the verdict said the router
        // lacked, which is what keeps a dense-fanning cell (25fv47's BTRAN sibling) regret-free.
        // Under the cancel the class ceiling is dropped for the same reason as the τ chain gate.
        let predicted_dense = self.hyper_cancel.get().is_none()
            && self.hyper_triangle.get().is_none()
            && self.col_density.get() > super::K_HYPER_COL_CLASS;
        if predicted_dense || !rhs.is_sparse(super::K_HYPER_COL_INPUT) {
            self.ftran_dense_fallback(rhs, out, &self.col_density);
            return;
        }
        let Some(support_len) = self.ftran_sparse_core(rhs, out) else {
            self.hyper_cancels.set(self.hyper_cancels.get() + 1);
            self.ftran_dense_fallback(rhs, out, &self.col_density);
            return;
        };
        self.sparse_col_ftran_hits
            .set(self.sparse_col_ftran_hits.get() + 1);
        Self::observe_density(&self.col_density, support_len, m);
    }

    fn btran_sparse(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "BTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // The sparse path is FT-aware — see `ftran_sparse`, including the result-density
        // gate on chained solves.
        //
        // Routing: by default the fixed `K_HYPER_BTRAN` density threshold (the shipped carry), whose
        // FT-chain guard (`predicted_dense` once an eta file is active) blanket-forces dense for a
        // whole eta-chain stretch — including the near-empty unit-`e_p` DSE-validation BTRANs riding
        // alongside the genuinely-dense pricing calls (the misroute, greenbea 25.3% of all BTRANs).
        //
        // With the STEP-2 routing enabled (`btran_cost_model`, default off, math-gated — see
        // `btran_route_dense`), a SURGICAL override reroutes ONLY the near-empty class: a 1-nnz seed
        // takes the sparse reachability path even mid-chain, no matter how high the dense calls dragged
        // the EWMA. Every other call keeps the carry's exact routing — the first STEP-2 cut replaced
        // the carry decision wholesale with a per-call input-nnz cost model and regressed 25fv47 1.37×
        // wall (its dense BTRANs have modest input nnz but ~70%-dense results; the EWMA routes them
        // dense correctly, the cost model wrongly routed them sparse). The sparse FT-aware path is
        // already live + validated for low-density chained calls; STEP-2 only widens it to the
        // near-empty seeds (math sign-off: BTRAN reaches over `l_col_adj` + `u_rows` + the eta
        // walk, none stale through an FT update, so support stays matched mid-chain; the residual is
        // benign `‖ρ‖²` reassociation, gated by the PROVE 1e-9 equivalence canary + the all-9-Optimal
        // verdict).
        let predicted_dense = self.hyper_cancel.get().is_none()
            && self.hyper_triangle.get().is_none()
            && !self.ft_etas.is_empty()
            && self.btran_density.get() > self.hyper_btran;
        let carry_dense = predicted_dense || !rhs.is_sparse(self.hyper_btran);
        let route_dense = if self.btran_cost_model.get() {
            // STEP-2: override the carry decision ONLY for the near-empty unit-`e_p` class (route
            // it sparse even mid-chain); everything else keeps the carry's exact routing.
            btran_route_dense(rhs.index.len(), carry_dense, m)
        } else {
            carry_dense
        };
        if route_dense {
            let mut dense_out = self.sparse_work.borrow_mut();
            self.btran(&rhs.values, &mut dense_out);
            out.scatter_from_dense(&dense_out);
            Self::observe_density(&self.btran_density, out.index.len(), m);
            #[cfg(feature = "btran-profile")]
            self.btran_profile
                .borrow_mut()
                .record(out.index.len(), m, true, self.hyper_btran);
            return;
        }
        self.sparse_btran_hits.set(self.sparse_btran_hits.get() + 1);

        // --- sparse path: the LU-transpose solve by reachability (FT-aware: the row etas and the
        // `u_perm` scatter run inside, in dense-path order). Seed it in step space (using
        // `out.values`): s[col_step[c]] = rhs[c]. The seed list and the returned support are reused
        // scratch (`step_seeds_buf`/`step_support_buf`) — no per-call allocation in the m-BTRAN DSE
        // weight-recompute storm (`recompute_dse_weights` → `btran_leaving_row` ×m). ---
        let mut step_seeds = self.step_seeds_buf.borrow_mut();
        step_seeds.clear();
        for &c in &rhs.index {
            let c = c as usize;
            let step = self.col_step[c];
            out.values[step] = rhs.values[c];
            step_seeds.push(step);
        }
        let mut step_support = self.step_support_buf.borrow_mut();
        let completed = match self.ft_scheme {
            FtScheme::Carry => {
                let done = self.lu_btran_sparse(
                    &mut out.values,
                    &step_seeds,
                    &mut step_support,
                    self.cancel_budget(),
                );
                // the packed scheme ticks each leg's reach itself; these two count the closure.
                if done {
                    self.work_tick(step_support.len());
                }
                done
            }
            FtScheme::Append => {
                self.ap_lu_btran_sparse(&mut out.values, &step_seeds, &mut step_support);
                self.work_tick(step_support.len());
                true
            }
            FtScheme::Packed => self.pk_lu_btran_sparse(
                &mut out.values,
                &step_seeds,
                &mut step_support,
                self.cancel_budget(),
            ),
        };
        if !completed {
            // the cancel: `out.values` is all-zero again; the dense path on the original
            // right-hand side, exactly as a dense-routed call.
            drop(step_seeds);
            drop(step_support);
            self.hyper_cancels.set(self.hyper_cancels.get() + 1);
            let mut dense_out = self.sparse_work.borrow_mut();
            self.btran(&rhs.values, &mut dense_out);
            out.scatter_from_dense(&dense_out);
            Self::observe_density(&self.btran_density, out.index.len(), m);
            #[cfg(feature = "btran-profile")]
            self.btran_profile
                .borrow_mut()
                .record(out.index.len(), m, true, self.hyper_btran);
            return;
        }

        // Scatter step-indexed solution back to original row indices (y = Pᵀ w) via `sparse_work`.
        // τ-share sizing: time the step→original un-permute — the BTRAN half of the prize (the
        // FTRAN would consume this step-space `out` directly under a share, skipping this round trip).
        #[cfg(feature = "ftran-profile")]
        let unperm_t0 = std::time::Instant::now();
        let mut work = self.sparse_work.borrow_mut();
        for &k in step_support.iter() {
            work[self.piv_row[k]] = out.values[k];
            out.values[k] = 0.0;
        }
        debug_assert!(out.index.is_empty());
        // numeric support, the dense path's own drop (see `ftran_sparse_core`).
        for &k in step_support.iter() {
            let row = self.piv_row[k];
            let v = work[row];
            work[row] = 0.0;
            if v.abs() > crate::lp::basis::SPARSE_ZERO_TOL {
                out.push(row, v);
            }
        }
        drop(work);
        #[cfg(feature = "ftran-profile")]
        self.tau_share_nanos
            .set(self.tau_share_nanos.get() + unperm_t0.elapsed().as_nanos() as u64);
        // structural count to the estimate (what the sparse path pays), numeric support handed on
        Self::observe_density(&self.btran_density, step_support.len(), m);
        #[cfg(feature = "btran-profile")]
        self.btran_profile
            .borrow_mut()
            .record(step_support.len(), m, false, self.hyper_btran);

        // STEP-2 PROVE canary (debug-assertions only). The cost model reroutes near-empty seeds
        // onto the sparse path even mid-chain (where the carry forced dense), so under PROVE we verify
        // every such rerouted call against the dense oracle live in the solve — the same support +
        // 1e-9 scale-relative contract as `tests/it/sparse_equivalence.rs`, but fired on the actual hard
        // tier under a long eta chain (the conditioning canary the numerics review asked for). The
        // shipped release path is untouched: gated on `debug_assertions` AND `btran_cost_model`.
        #[cfg(debug_assertions)]
        if self.btran_cost_model.get() {
            self.assert_sparse_btran_matches_dense(rhs, out, m);
        }
    }

    fn btran_row_norms(&self, out: &mut [f64]) -> bool {
        // the blocked kernel walks the CARRY's U shapes (`u_rows` step order, `diag`,
        // `u_perm`) — under the append scheme those frames don't describe the live factor, so the
        // recompute routes through the scheme's own per-row BTRANs (correct, unbatched; a
        // sequence-order port of the batched pass is phase-4 work iff the scheme wins its gates).
        if self.ft_scheme == FtScheme::Append {
            return false;
        }
        // The packed scheme shares the carry's frames exactly while the sequence is the
        // identity — a fresh factor with no update yet (`u_rows`, `diag`, identity `u_perm`),
        // which is where the refactorize-time recompute runs. Past the first update the
        // sequence order and the pivots diverge from those frames: the per-row route.
        if self.ft_scheme == FtScheme::Packed && !self.ft_etas.is_empty() {
            return false;
        }
        // armed → the blocked multi-RHS kernel; off → false, caller keeps the per-row carry.
        if !self.dse_recompute_batched.get() {
            return false;
        }
        self.btran_row_norms_batched(out);
        true
    }

    fn update_with_pivot_row(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        entering_col: &[(usize, f64)],
        pivotal_row: &super::SparseVec,
    ) -> bool {
        // seam contract (debug builds): `pivotal_row` must be the pivotal row of `B⁻¹` for the
        // basis this update is applied to — then `ρᵀa_q` is the pivot element computed row-wise,
        // and must agree with the FTRAN image's `col[leaving]` (the ADR 0020 (the alpha cross-check is the dual spine's drift signal) cross-check
        // identity). The whole suite certifies the handshake through this.
        let (rows, vals) = self.split_entering(entering_col);
        self.check_alpha_seam(leaving, ftran_col, &rows, &vals, pivotal_row);
        // The carry scheme ignores ρ (the append scheme is its consumer).
        let _ = pivotal_row;
        self.update_slices(leaving, ftran_col, &rows, &vals)
    }

    fn arm_spike_stash(&self) {
        if self.ft_spike_reuse {
            self.spike_stash_armed.set(true);
        }
    }

    fn arm_pivot_row_stash(&self, row: usize) {
        // Only the packed scheme consumes the partial; the arm names the pivot row the caller
        // is about to BTRAN (`e_row` seeds base row `col_step[row]`), so the update can verify
        // the stash is the leaving row's before consuming it.
        if self.ft_scheme == FtScheme::Packed {
            self.pk_rho_arm.set(self.col_step[row] as u32);
        }
    }

    fn update(&mut self, leaving: usize, ftran_col: &[f64], entering_col: &[(usize, f64)]) -> bool {
        // The `(row, value)` form is the trait's original surface, kept for implementors and
        // callers that hold an AoS column. The driver does not: it hands the column store's own
        // two slices to `update_csc` below, so this split costs nothing on the solve path.
        let (rows, vals) = self.split_entering(entering_col);
        self.update_slices(leaving, ftran_col, &rows, &vals)
    }

    fn update_csc(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        rows: &[u32],
        vals: &[f64],
    ) -> bool {
        self.update_slices(leaving, ftran_col, rows, vals)
    }

    fn update_with_pivot_row_csc(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        rows: &[u32],
        vals: &[f64],
        pivotal_row: &super::SparseVec,
    ) -> bool {
        self.check_alpha_seam(leaving, ftran_col, rows, vals, pivotal_row);
        // The carry scheme ignores ρ (the append scheme is its consumer).
        let _ = pivotal_row;
        self.update_slices(leaving, ftran_col, rows, vals)
    }

    fn needs_refactorize(&self) -> bool {
        let chain = self.ft_etas.len();
        if self.drift_rebuild.get() {
            return true;
        }
        // the amortized clock (`Options::rebuild_amortized_clock`) defers the count budget while the
        // forward solves' work in the update part is still below the rebuild's own, up to the
        // memory guard: it only ever lengthens a chain the budget would cut. Disarmed on the carry.
        if chain >= self.eta_budget.get() {
            // only the packed scheme's forward solves tick the update part, so another scheme
            // keeps the fixed budget.
            if !self.rebuild_amortized_clock.get()
                || !matches!(self.ft_scheme, FtScheme::Packed)
                || chain >= ETA_CHAIN_GUARD
                || self.update_ticks.get() >= self.build_ticks.get()
            {
                if chain > self.eta_budget.get() {
                    self.amortized_trips.set(self.amortized_trips.get() + 1);
                }
                return true;
            }
        }
        // the eta-walk work clock (`Options::rebuild_work_clock`): the nodes the solves' reaches
        // have visited since the rebuild against the fresh factor's fill — both sides of the
        // trade in deterministic counts, one constant. Disarmed (`None`) on the carry.
        // `base_fill` is the off-diagonal fill (zero on a slack basis), so the factor's work is
        // its nonzeros with the `m` diagonal entries every solve walks too.
        if let Some(rho) = self.work_clock_rho.get()
            && self.walk_work.get() as f64 > rho * (self.base_fill + self.m) as f64
        {
            self.work_clock_trips.set(self.work_clock_trips.get() + 1);
            return true;
        }
        // synthetic clock (default None = the shipped count-budget carry): rebuild when the
        // eta file's accumulated work (multiplier nnz — what every FTRAN/BTRAN streams on top of
        // the base factor) exceeds α × the cached base fill (a fresh-rebuild cost estimate in the
        // same units). Deterministic work units, one branch when disarmed.
        self.refactor_clock_alpha
            .get()
            .is_some_and(|alpha| self.ft_etas.nnz() as f64 > alpha * self.base_fill as f64)
    }

    fn eta_count(&self) -> usize {
        self.ft_etas.len()
    }

    fn eta_budget(&self) -> usize {
        self.eta_budget.get()
    }

    fn request_refactorize(&self) {
        self.drift_rebuild.set(true);
    }

    fn set_eta_budget_hint(&self, k: Option<usize>) {
        if let Some(k) = k {
            self.eta_budget.set(k.max(1));
        }
    }

    fn set_work_clock_hint(&self, rho: Option<f64>) {
        self.work_clock_rho
            .set(rho.filter(|r| r.is_finite() && *r > 0.0));
    }

    fn work_clock_refactorizes(&self) -> u64 {
        self.work_clock_trips.get()
    }

    fn set_amortized_clock_hint(&self, on: bool) {
        self.rebuild_amortized_clock.set(on);
    }

    fn amortized_clock_refactorizes(&self) -> u64 {
        self.amortized_trips.get()
    }

    fn work(&self) -> u64 {
        self.work_done.get()
    }

    fn base_lu_nnz(&self) -> usize {
        SparseLu::base_lu_nnz(self)
    }

    fn sparse_col_ftran_count(&self) -> u64 {
        SparseLu::sparse_col_ftran_count(self)
    }

    fn sparse_btran_count(&self) -> u64 {
        SparseLu::sparse_btran_count(self)
    }

    fn append_update_count(&self) -> u64 {
        SparseLu::append_update_count(self)
    }

    fn adj_guard_relaxed_count(&self) -> u64 {
        self.adj_guard_relaxed_patches.get()
    }

    fn col_route_sparse(&self, rhs_nnz: usize) -> bool {
        // Must mirror `ftran_sparse_col`'s predicate exactly: the class ceiling AND the strict
        // per-call input gate (`is_sparse` is a strict `<` on `nnz/m`).
        self.m != 0
            && self.col_density.get() <= super::K_HYPER_COL_CLASS
            && (rhs_nnz as f64) < super::K_HYPER_COL_INPUT * self.m as f64
    }

    fn observe_col_result(&self, result: &[f64]) {
        // The O(m) support count is 10-20% of a dense solve's cost, so the estimator cannot be fed
        // the whole result on every call — the first ABBA measured that fallback tax at +3-11%
        // wall on the never-firing cells. Both schemes below therefore spend the same budget,
        // `m / K_COL_OBS_STRIDE` positions per dense-routed solve; they differ only in which
        // direction they stride.
        let tick = self.col_obs_tick.get().wrapping_add(1);
        self.col_obs_tick.set(tick);

        if self.density_sampling {
            // Stride in SPACE: every call, a `1/K_COL_OBS_STRIDE` sample of the result, with the
            // phase rotated by the tick so consecutive observations never sample the same residue
            // class (a basis permutation can leave structure on a fixed stride; rotating removes
            // the aliasing at no cost).
            let stride = super::K_COL_OBS_STRIDE as usize;
            let phase = (tick as usize) % stride;
            let mut seen = 0usize;
            let mut support = 0usize;
            for v in result.iter().skip(phase).step_by(stride) {
                seen += 1;
                support += usize::from(v.abs() > crate::lp::basis::SPARSE_ZERO_TOL);
            }
            if seen != 0 {
                // `seen`, not `m`: the density is estimated on what was looked at.
                self.col_obs_feeds
                    .set(self.col_obs_feeds.get().wrapping_add(1));
                Self::observe_density(&self.col_density, support, seen);
            }
            return;
        }

        // Stride in TIME (the carry): every `K_COL_OBS_STRIDE`-th dense-routed solve, all of it.
        // The asymmetric EWMA parks fast — one observed dense result lifts it past the ceiling —
        // and can un-park when the regime turns sparse, but only at 1/STRIDE the observation rate.
        if !tick.is_multiple_of(super::K_COL_OBS_STRIDE) {
            return;
        }
        let support = result
            .iter()
            .filter(|v| v.abs() > crate::lp::basis::SPARSE_ZERO_TOL)
            .count();
        self.col_obs_feeds
            .set(self.col_obs_feeds.get().wrapping_add(1));
        Self::observe_density(&self.col_density, support, self.m);
    }

    fn set_col_obs_sampled(&mut self, on: bool) {
        self.density_sampling = on;
    }

    fn col_obs_feed_count(&self) -> u64 {
        self.col_obs_feeds.get()
    }

    fn set_u_back_colscatter(&mut self, on: bool) {
        self.u_back_column_scatter = on;
    }

    fn set_ft_scheme_append(&mut self, on: bool) {
        self.ft_scheme = if on {
            FtScheme::Append
        } else {
            FtScheme::Carry
        };
    }

    fn set_ft_scheme_packed(&mut self, on: bool) {
        // Applied after the append setter at construction. `packed` is the shipped default, so an
        // explicitly named `append` keeps precedence over it: `on` only lands on a scheme nothing
        // else claimed (the carry).
        if on {
            if self.ft_scheme == FtScheme::Carry {
                self.ft_scheme = FtScheme::Packed;
            }
        } else if self.ft_scheme == FtScheme::Packed {
            self.ft_scheme = FtScheme::Carry;
        }
    }

    fn packed_update_count(&self) -> u64 {
        SparseLu::packed_update_count(self)
    }

    fn set_ft_update_column_u(&mut self, on: bool) {
        self.column_driven_update = on;
    }

    fn set_adj_guard_consumption(&mut self, on: bool) {
        self.column_driven_consumption_guard = on;
    }

    fn set_u_anchor(&mut self, on: bool) {
        self.column_driven_anchor = on;
    }

    fn set_ft_shift_rides_elim(&mut self, on: bool) {
        self.shift_in_elimination = on;
    }

    fn anchor_update_count(&self) -> u64 {
        self.anchor_updates.get()
    }

    fn shift_elim_update_count(&self) -> u64 {
        self.shift_elim_updates.get()
    }

    fn shift_elim_entry_count(&self) -> u64 {
        self.shift_elim_entries.get()
    }
}

/// Shared bodies of the routed sparse-FTRAN entry points ([`Basis::ftran_sparse`] and the
/// class-routed [`Basis::ftran_sparse_col`]) — the routing predicates and class estimators differ
/// per entry point; the dense fallback and the reachability solve are identical.
impl SparseLu {
    /// The entering-column FTRAN on a chosen route, for timing the reachability path against the
    /// dense sweep on the same right-hand side: `sparse` runs the reachability solve (falling back
    /// to the dense sweep only when it cancels), otherwise the dense sweep. Returns whether the
    /// reachability solve produced the result. Measurement only.
    #[cfg(feature = "solve-bench")]
    pub fn ftran_col_forced(
        &self,
        rhs: &super::SparseVec,
        out: &mut super::SparseVec,
        sparse: bool,
    ) -> bool {
        out.clear();
        if sparse && self.ftran_sparse_core(rhs, out).is_some() {
            return true;
        }
        out.clear();
        self.ftran_dense_fallback(rhs, out, &self.col_density);
        false
    }

    /// Dense fallback for a routed sparse-entry FTRAN: run the dense solve into the independent
    /// `sparse_work` scratch (`self.ftran` borrows `self.work` internally), read the support out
    /// into `out`, and feed the given **class** result-density estimator.
    fn ftran_dense_fallback(
        &self,
        rhs: &super::SparseVec,
        out: &mut super::SparseVec,
        density: &std::cell::Cell<f64>,
    ) {
        let mut dense_out = self.sparse_work.borrow_mut();
        if rhs.is_dense() {
            self.ftran(&rhs.values, &mut dense_out);
        } else {
            // the right-hand side lists its support: seed the dense solve from it instead of
            // gathering all `m` entries through the permutation.
            let mut seeds = rhs.index.iter().map(|&r| (r, rhs.values[r as usize]));
            self.ftran_seeded(&mut seeds, &mut dense_out);
        }
        out.scatter_from_dense(&dense_out);
        Self::observe_density(density, out.index.len(), self.m);
    }

    /// The dense fallback for a densely read result: under the lean dense seam the solve goes
    /// straight into `out.values` and the vector is dense-marked; otherwise the listing fallback.
    fn ftran_dense_fallback_marked(
        &self,
        rhs: &super::SparseVec,
        out: &mut super::SparseVec,
        density: &std::cell::Cell<f64>,
    ) {
        if !self.dense_solve_lean.get() {
            self.ftran_dense_fallback(rhs, out, density);
            return;
        }
        debug_assert!(
            out.index.is_empty() && !out.dense,
            "cleared before the solve"
        );
        if rhs.is_dense() {
            self.ftran(&rhs.values, &mut out.values);
        } else {
            let mut seeds = rhs.index.iter().map(|&r| (r, rhs.values[r as usize]));
            self.ftran_seeded(&mut seeds, &mut out.values);
        }
        let mut support = 0usize;
        for v in out.values.iter_mut().take(self.m) {
            if v.abs() > super::super::SPARSE_ZERO_TOL {
                support += 1;
            } else {
                *v = 0.0;
            }
        }
        out.mark_dense(support);
        Self::observe_density(density, support, self.m);
    }

    /// The hyper-sparse FTRAN path body shared by the routed entry points: seed `out` in step
    /// space from `rhs`, run the reachability LU solve (FT-aware), and scatter back to
    /// original column indices. Returns the step-support length — the caller's result-density
    /// observation. `out` must be cleared on entry.
    fn ftran_sparse_core(
        &self,
        rhs: &super::SparseVec,
        out: &mut super::SparseVec,
    ) -> Option<usize> {
        // Use `out.values` as the step-indexed work buffer (empty/zero on entry after `clear`). Seed
        // it with the RHS in step space: y[row_step[r]] = rhs[r]. The seed list and the returned
        // support are reused scratch (`step_seeds_buf`/`step_support_buf`) — no per-call allocation
        // in the m-BTRAN DSE-recompute storm.
        let mut step_seeds = self.step_seeds_buf.borrow_mut();
        step_seeds.clear();
        // τ-share sizing: time the original→step seed scatter — the τ-FTRAN half of the prize.
        // (Class-shared: with col routing armed, col-class seeds land here too.)
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for &r in &rhs.index {
            let r = r as usize;
            let step = self.row_step[r];
            out.values[step] = rhs.values[r];
            step_seeds.push(step);
        }
        #[cfg(feature = "ftran-profile")]
        self.tau_share_nanos
            .set(self.tau_share_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        let mut step_support = self.step_support_buf.borrow_mut();
        let completed = match self.ft_scheme {
            FtScheme::Carry => {
                let done = self.lu_ftran_sparse(
                    &mut out.values,
                    &step_seeds,
                    &mut step_support,
                    self.cancel_budget(),
                );
                // the packed scheme ticks each leg's reach itself; these two count the closure.
                if done {
                    self.work_tick(step_support.len());
                }
                done
            }
            FtScheme::Append => {
                self.ap_lu_ftran_sparse(&mut out.values, &step_seeds, &mut step_support);
                self.work_tick(step_support.len());
                true
            }
            FtScheme::Packed => self.pk_lu_ftran_sparse(
                &mut out.values,
                &step_seeds,
                &mut step_support,
                self.cancel_budget(),
            ),
        };
        if !completed {
            return None; // `out.values` is all-zero again; the caller takes the dense path
        }

        // Scatter the step-indexed solution to original column indices via the `sparse_work` buffer,
        // then move it into the dual-form `out` (whose `values` we first zero over the step support).
        let mut work = self.sparse_work.borrow_mut();
        for &k in step_support.iter() {
            work[self.piv_col[k]] = out.values[k];
            out.values[k] = 0.0;
        }
        debug_assert!(out.index.is_empty());
        // ADR 0073 (the hyper-sparse solves hand on a numeric support): the support handed out
        // is the NUMERIC one — the same `SPARSE_ZERO_TOL` drop the dense path applies in
        // `scatter_from_dense`. The structural closure is what the reach marks,
        // and on an FT-chained node LP about half of it carries an exact zero (a zero seed's
        // whole downstream); handing those on as the next solve's seeds (τ's seeds are the
        // BTRAN's output) grows every later reach and the class density estimates with it.
        for &k in step_support.iter() {
            let col = self.piv_col[k];
            let v = work[col];
            work[col] = 0.0;
            if v.abs() > crate::lp::basis::SPARSE_ZERO_TOL {
                out.push(col, v);
            }
        }
        // The routing estimate keeps reading the STRUCTURAL count: it is what the sparse path
        // pays (the reach it marks and sorts), and a numeric count under it routes dense-reach
        // calls sparse. Only the handed-on support is numeric.
        Some(step_support.len())
    }
}

/// The update path's internals, shared by the trait's `(row, value)` entry points and the
/// column-store two-slice ones.
impl SparseLu {
    /// The seam contract (debug builds only): `pivotal_row` must be the pivotal row of `B⁻¹` for
    /// the basis this update is applied to — then `ρᵀa_q` is the pivot element computed row-wise
    /// and must agree with the FTRAN image's `col[leaving]` (the ADR 0020 cross-check identity —
    /// the alpha cross-check is the dual spine's drift signal). The whole suite certifies the
    /// handshake through this. Where the comparison has no digits to compare, it is not made:
    /// see [`alpha_seam_holds`].
    fn check_alpha_seam(
        &self,
        leaving: usize,
        ftran_col: &[f64],
        aq_rows: &[u32],
        aq_vals: &[f64],
        pivotal_row: &super::SparseVec,
    ) {
        #[cfg(debug_assertions)]
        {
            let (alpha_row, row_terms) =
                aq_rows
                    .iter()
                    .zip(aq_vals)
                    .fold((0.0_f64, 0.0_f64), |(sum, mag), (&r, &v)| {
                        let term = pivotal_row.values[r as usize] * v;
                        (sum + term, mag + term.abs())
                    });
            let alpha_col = ftran_col[leaving];
            debug_assert!(
                alpha_seam_holds(alpha_row, alpha_col, row_terms),
                "seam contract violated: rho^T a_q = {alpha_row} vs col[leaving] = {alpha_col}"
            );
        }
        #[cfg(not(debug_assertions))]
        {
            let _ = (leaving, ftran_col, aq_rows, aq_vals, pivotal_row);
        }
    }

    /// Split an AoS entering column into the two-slice form the update schemes take. Only the
    /// trait's `(row, value)` entry point reaches this; the driver never does.
    fn split_entering(&self, entering_col: &[(usize, f64)]) -> (Vec<u32>, Vec<f64>) {
        let mut rows = Vec::with_capacity(entering_col.len());
        let mut vals = Vec::with_capacity(entering_col.len());
        for &(r, v) in entering_col {
            rows.push(u32::try_from(r).expect("row index fits u32 (m < u32::MAX)"));
            vals.push(v);
        }
        (rows, vals)
    }

    fn update_slices(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        aq_rows: &[u32],
        aq_vals: &[f64],
    ) -> bool {
        if ftran_col[leaving].abs() <= ZERO_PIVOT {
            return false;
        }
        // time the whole per-pivot update (either scheme) — the denominator for the
        // per-pivot alloc share `ft_alloc_nanos / ft_update_nanos`.
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let ok = match self.ft_scheme {
            // the packed update counts its own eta and spike; the other two schemes count the
            // entering column they consume.
            FtScheme::Carry => {
                self.work_tick(aq_rows.len());
                self.ft_update(leaving, aq_rows, aq_vals)
            }
            FtScheme::Append => {
                self.work_tick(aq_rows.len());
                self.ap_update(leaving, ftran_col, aq_rows, aq_vals)
            }
            FtScheme::Packed => self.pk_update(leaving, ftran_col, aq_rows, aq_vals),
        };
        #[cfg(feature = "ftran-profile")]
        self.ft_update_nanos
            .set(self.ft_update_nanos.get() + u_t0.elapsed().as_nanos() as u64);
        ok
    }
}

/// Whether the seam contract holds for one pivot: the row-wise reading `ρᵀa_q` and the column-wise
/// reading `col[leaving]` agree to `1e-5` relative, or the two cannot be compared.
///
/// Two cases carry no digits to compare, and in both the contract says nothing:
///
/// - either reading is round-off around zero in absolute terms (`≤ 1e-9`);
/// - the row-wise dot product cancelled so far that its own rounding error — at least
///   `ε · Σ|ρ_r·a_rq|` (`row_terms`) — already reaches the band. Its sum then has fewer
///   significant digits than the `1e-5` the band asks for.
///
/// The drift guard bounds the two readings only once an eta has been applied: on a fresh
/// factorization a disagreement cannot be drift and the guard lets the pivot through. The dual's
/// small-pivot floor normally refuses such a pivot, but its last-resort relaxation admits every
/// pivot, and there a pivot whose row reading is the remainder of a cancelled sum reaches the
/// update — measured on one: four terms whose magnitudes sum to `7.6e10`, leaving `−1.14e-5`.
/// That pivot is numerically zero relative to the terms that formed it, so disagreement there is
/// not a wiring defect, and asserting on it failed a solve whose answer is certified
/// independently.
#[cfg(any(debug_assertions, test))]
fn alpha_seam_holds(alpha_row: f64, alpha_col: f64, row_terms: f64) -> bool {
    if alpha_col.abs().min(alpha_row.abs()) <= 1e-9 {
        return true;
    }
    let band = 1e-5 * alpha_col.abs().max(alpha_row.abs());
    if f64::EPSILON * row_terms >= band {
        return true;
    }
    (alpha_row - alpha_col).abs() <= band
}

#[cfg(test)]
mod alpha_seam_tests {
    use super::alpha_seam_holds;

    #[test]
    fn agreeing_readings_hold() {
        assert!(alpha_seam_holds(0.5, 0.5 * (1.0 + 1e-7), 1.0));
    }

    #[test]
    fn a_disagreement_on_a_meaningful_pivot_breaks_the_contract() {
        assert!(!alpha_seam_holds(0.5, 0.6, 1.0));
        assert!(!alpha_seam_holds(1e-3, 2e-3, 1e3));
    }

    #[test]
    fn readings_that_are_round_off_around_zero_are_not_compared() {
        assert!(alpha_seam_holds(1e-10, 5e-10, 1.0));
    }

    /// The pivot the last-resort relaxation admitted on `vol1` (presolve off): the row reading is
    /// `3·2⁻¹⁸`, left by four terms whose magnitudes sum to `7.6e10`, and the column reading differs
    /// by 60%. The
    /// same pair on a row that did not cancel is a violation — the cancellation is what exempts it.
    #[test]
    fn a_row_reading_cancelled_below_the_band_is_not_compared() {
        let (row, col) = (-1.144_409_179_687_5e-5, -1.844_525_288_473_592e-5);
        assert!(alpha_seam_holds(row, col, 7.6e10));
        assert!(!alpha_seam_holds(row, col, 1.0));
    }
}
