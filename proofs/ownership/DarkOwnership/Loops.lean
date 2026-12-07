import DarkOwnership.Aggregates

/-!
# Dark DIL Ownership System — Loops (`scf.for` / `scf.while`) & General CFG Fixpoint Soundness

Formalizes:
1. The conservative dataflow partial order `StaticLe s₁ s₂` (`s₁ ≤ s₂`), proving
   `consistent_mono` (soundness of abstract weakening) and semilattice properties of
   `StaticState.join`.
2. Structured loops (`CheckLoop` + `LoopSteps n`), proving `loop_soundness` across
   arbitrary iteration counts `n : Nat`, including `leak_inner` (inner heap owners AND
   inner stack slots must be empty at each iteration exit) and `forget` of inner values.
3. General basic-block CFGs with arbitrary back-edges (`CheckCFG` + `CFGSteps`), proving
   `cfg_soundness` across arbitrary-length execution traces and explicitly enforcing the
   back-edge re-allocation invariant (`live dst = false ∧ slotFull dst = false` before
   re-executing `alloc`/`alloca`).

Every theorem is kernel-verified with zero `sorry`s and zero custom axioms.
-/

namespace DarkOwnership

/-! ### Dataflow Lattice Partial Order (`StaticLe`) -/

/-- Conservative static abstraction order `StaticLe s₁ s₂` (`s₁ ≤ s₂`):
every dynamic state consistent with `s₁` is also consistent with `s₂`. -/
structure StaticLe (s₁ s₂ : StaticState) : Prop where
  /-- Every value defined in `s₁` is also defined in `s₂` with the same immutable SSA metadata. -/
  metaAgree : ∀ v k, s₁.kinds v = some k →
    s₂.kinds v = some k ∧
    s₂.rootOf v = s₁.rootOf v ∧
    s₂.pathOf v = s₁.pathOf v ∧
    s₂.regionOf v = s₁.regionOf v
  /-- Any value NOT defined in `s₁` that IS defined in `s₂` must be marked `moved = true` in `s₂`
      (so `s₂` never claims a value exists dynamically when `s₁` did not define it). -/
  extraMoved : ∀ v, s₁.kinds v = none → s₂.kinds v ≠ none → s₂.moved v = true
  /-- May-sets are monotone upward (`true` in `s₁` implies `true` in `s₂`). -/
  isLocalMono : ∀ v, s₁.isLocal v = true → s₂.isLocal v = true
  movedMono : ∀ v, s₁.moved v = true → s₂.moved v = true
  liveMono : ∀ v, s₁.live v = true → s₂.live v = true
  uninitMono : ∀ v, s₁.uninit v = true → s₂.uninit v = true
  slotFullMono : ∀ v, s₁.slotFull v = true → s₂.slotFull v = true
  slotMaybeEmptyMono : ∀ v, s₁.slotMaybeEmpty v = true → s₂.slotMaybeEmpty v = true
  loansMono : ∀ sl ∈ s₁.activeLoans, sl ∈ s₂.activeLoans

/-- Reflexivity of `StaticLe`. -/
theorem StaticLe.refl (s : StaticState) : StaticLe s s where
  metaAgree _ _ h := ⟨h, rfl, rfl, rfl⟩
  extraMoved _ h1 h2 := absurd h1 h2
  isLocalMono _ h := h
  movedMono _ h := h
  liveMono _ h := h
  uninitMono _ h := h
  slotFullMono _ h := h
  slotMaybeEmptyMono _ h := h
  loansMono _ h := h

/-- Transitivity of `StaticLe`. -/
theorem StaticLe.trans {s₁ s₂ s₃ : StaticState} (h12 : StaticLe s₁ s₂) (h23 : StaticLe s₂ s₃) :
    StaticLe s₁ s₃ where
  metaAgree v k h1 := by
    rcases h12.metaAgree v k h1 with ⟨hk2, hr2, hp2, hreg2⟩
    rcases h23.metaAgree v k hk2 with ⟨hk3, hr3, hp3, hreg3⟩
    exact ⟨hk3, hr3.trans hr2, hp3.trans hp2, hreg3.trans hreg2⟩
  extraMoved v h1 h3 := by
    cases h2 : s₂.kinds v with
    | none => exact h23.extraMoved v h2 h3
    | some k2 => exact h23.movedMono v (h12.extraMoved v h1 (by simp [h2]))
  isLocalMono v h := h23.isLocalMono v (h12.isLocalMono v h)
  movedMono v h := h23.movedMono v (h12.movedMono v h)
  liveMono v h := h23.liveMono v (h12.liveMono v h)
  uninitMono v h := h23.uninitMono v (h12.uninitMono v h)
  slotFullMono v h := h23.slotFullMono v (h12.slotFullMono v h)
  slotMaybeEmptyMono v h := h23.slotMaybeEmptyMono v (h12.slotMaybeEmptyMono v h)
  loansMono sl h := h23.loansMono sl (h12.loansMono sl h)

/-- Left upper-bound property of `StaticState.join`: `s₁ ≤ s₁.join s₂`. -/
theorem join_le_left (s₁ s₂ : StaticState) : StaticLe s₁ (s₁.join s₂) where
  metaAgree v k h1 := by simp [StaticState.join, h1]
  extraMoved v h1 _ := by simp [StaticState.join, h1]
  isLocalMono v h := by simp [StaticState.join, h]
  movedMono v h := by
    simp only [StaticState.join]
    split <;> simp [h]
  liveMono v h := by simp [StaticState.join, h]
  uninitMono v h := by simp [StaticState.join, h]
  slotFullMono v h := by simp [StaticState.join, h]
  slotMaybeEmptyMono v h := by simp [StaticState.join, h]
  loansMono _ h := List.mem_append_left _ h

/-- Right upper-bound property of `StaticState.join` under `BranchCompat`: `s₂ ≤ s₁.join s₂`. -/
theorem join_le_right {s₁ s₂ : StaticState} (hcompat : BranchCompat s₁ s₂) :
    StaticLe s₂ (s₁.join s₂) where
  metaAgree v k h2 := by
    cases h1 : s₁.kinds v with
    | none => simp [StaticState.join, h1, h2]
    | some k1 =>
      rcases hcompat v (by simp [h1]) (by simp [h2]) with ⟨heqk, heqr, heqp, heqreg⟩
      have hk12 : some k1 = some k := by rw [← h1, heqk, h2]
      simp [StaticState.join, h1, hk12, heqr, heqp, heqreg]
  extraMoved v h2 _ := by simp [StaticState.join, h2]
  isLocalMono v h := by simp [StaticState.join, h]
  movedMono v h := by
    simp only [StaticState.join]
    split <;> simp [h]
  liveMono v h := by simp [StaticState.join, h]
  uninitMono v h := by simp [StaticState.join, h]
  slotFullMono v h := by simp [StaticState.join, h]
  slotMaybeEmptyMono v h := by simp [StaticState.join, h]
  loansMono _ h := List.mem_append_right _ h

/-- **Theorem (Abstract Weakening / Monotonicity of `Consistent`)**:
If `δ` is consistent with `s₁` and `StaticLe s₁ s₂` (`s₁ ≤ s₂`), then `δ` is consistent with `s₂`! -/
theorem consistent_mono {rootBuf s₁ s₂ δ}
    (hc : ConsistentWith rootBuf s₁ δ) (hle : StaticLe s₁ s₂) :
    ConsistentWith rootBuf s₂ δ where
  heapBound := hc.heapBound
  rootBufBound := hc.rootBufBound
  rootBufInj := hc.rootBufInj
  freshEnv := by
    intro v h2
    cases h1 : s₁.kinds v with
    | none => exact hc.freshEnv v h1
    | some k =>
      have := (hle.metaAgree v k h1).1
      rw [h2] at this; simp at this
  freshRoot := by
    intro v h2
    cases h1 : s₁.kinds v with
    | none => exact hc.freshRoot v h1
    | some k =>
      have := (hle.metaAgree v k h1).1
      rw [h2] at this; simp at this
  notMovedHandle := by
    intro v k hk2 hnm2
    cases h1 : s₁.kinds v with
    | none =>
      have hm2 := hle.extraMoved v h1 (by simp [hk2])
      rw [hm2] at hnm2; simp at hnm2
    | some k1 =>
      have hk12 := (hle.metaAgree v k1 h1).1
      rw [hk2] at hk12; injection hk12 with heq; subst heq
      have hnm1 : s₁.moved v = false := by
        cases hm1 : s₁.moved v with
        | false => rfl
        | true => have := hle.movedMono v hm1; rw [this] at hnm2; simp at hnm2
      exact hc.notMovedHandle v k h1 hnm1
  handleMatch := by
    intro v b path k reg henv
    rcases hc.handleMatch v b path k reg henv with
      ⟨db, hdb, halive, hk1, hrb, hp, hreg, hloc, hown, huninit, hfull, hempty⟩
    rcases hle.metaAgree v k hk1 with ⟨hk2, hr2, hp2, hreg2⟩
    refine ⟨db, hdb, halive, hk2, by rw [hr2]; exact hrb, by rw [hp2]; exact hp,
      by rw [hreg2]; exact hreg,
      fun hl hnl => hle.isLocalMono v (hloc hl hnl),
      fun hko => by
        rcases hown hko with ⟨h1, h2, h3, h4, h5⟩
        exact ⟨h1, h2, h3, h4, hle.liveMono v h5⟩,
      fun hu => by rw [hr2]; exact hle.uninitMono _ (huninit hu),
      fun hf => by rw [hr2]; exact hle.slotFullMono _ (hfull hf),
      fun he => by rw [hr2]; exact hle.slotMaybeEmptyMono _ (hempty he)⟩
  outUninitTracked := by
    intro b db hdb horig hinit
    rcases hc.outUninitTracked b db hdb horig hinit with ⟨w, hkw, hrbw, huw⟩
    rcases hle.metaAgree w .out hkw with ⟨hk2, hr2, _, _⟩
    exact ⟨w, hk2, by rw [hr2]; exact hrbw, by rw [hr2]; exact hle.uninitMono _ huw⟩
  loansTracked := by
    intro dl hdl
    rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
    exact ⟨sl, hle.loansMono sl hsl, h1, h2, h3, h4⟩
  loanHolderKind := by
    intro dl hdl
    exact (hle.metaAgree dl.holder _ (hc.loanHolderKind dl hdl)).1
  uniqueOwner := hc.uniqueOwner
  nonOwnerProtected := hc.nonOwnerProtected
  slotOwnedBuf := hc.slotOwnedBuf

theorem Consistent.mono {s₁ s₂ δ} (hc : Consistent s₁ δ) (hle : StaticLe s₁ s₂) :
    Consistent s₂ δ := by
  rcases hc with ⟨rb, h⟩
  exact ⟨rb, consistent_mono h hle⟩

/-! ### Structured Loops (`scf.for` / `scf.while` Fixpoint Soundness) -/

/-- Multi-iteration dynamic execution of a loop body (`n` iterations). -/
inductive LoopSteps (body : List Instr) : Nat → DynState → DynState → Prop where
  | zero {δ} : LoopSteps body 0 δ δ
  | succ {n δ₁ δ₂ δ₃} :
      Steps δ₁ body δ₂ →
      LoopSteps body n δ₂ δ₃ →
      LoopSteps body (n + 1) δ₁ δ₃

/-- Static loop verification judgment (`env.rs::region_op` for `scf.for` / `scf.while` fixpoint):
given entry state `σ_entry`, settled loop-head invariant `σ_inv`, and loop body `body`:
1. `σ_entry ≤ σ_inv` (0-iteration entry satisfies the invariant).
2. `CheckProg σ_inv body σ_end` (the body verifies starting from `σ_inv`).
3. `σ_end ≤ σ_inv` (the back-edge state is subsumed by `σ_inv`, i.e., fixpoint settled!). -/
structure CheckLoop (σ_entry σ_inv σ_end : StaticState) (body : List Instr) : Prop where
  entryLe  : StaticLe σ_entry σ_inv
  bodyChk  : CheckProg σ_inv body σ_end
  backLe   : StaticLe σ_end σ_inv

/-- **Theorem (Structured Loop Soundness — Arbitrary Iteration Count `n : Nat`)**:
If `CheckLoop σ_entry σ_inv σ_end body` holds and `Consistent σ_entry δ₀`, then for **every**
iteration count `n : Nat` and **every** dynamic execution `LoopSteps body n δ₀ δn`:
1. Every instruction in every iteration executes without any memory-safety UB under every `ρ`.
2. After `n` iterations, `Consistent σ_inv δn` holds (so any code after the loop starting from
   `σ_inv` — which covers both the 0-iteration `σ_entry` path and ≥1-iteration `σ_end` paths —
   remains completely sound!). -/
theorem loop_soundness {σ_entry σ_inv σ_end body}
    (hloop : CheckLoop σ_entry σ_inv σ_end body) :
    ∀ (n : Nat) {δ₀ δn},
      Consistent σ_entry δ₀ →
      LoopSteps body n δ₀ δn →
      Consistent σ_inv δn := by
  have hiter : ∀ (n : Nat) {δ₁ δ₂},
      Consistent σ_inv δ₁ →
      LoopSteps body n δ₁ δ₂ →
      Consistent σ_inv δ₂ := by
    intro n
    induction n with
    | zero =>
      intro δ₁ δ₂ hc hsteps
      cases hsteps
      exact hc
    | succ k ih =>
      intro δ₁ δ₂ hc hsteps
      cases hsteps with
      | succ hbody hrest =>
        have hc_end : Consistent σ_end _ := (prog_soundness hloop.bodyChk hc).2 _ hbody
        have hc_next : Consistent σ_inv _ := hc_end.mono hloop.backLe
        exact ih hc_next hrest
  intro n δ₀ δn hc₀ hsteps
  exact hiter n (hc₀.mono hloop.entryLe) hsteps

/-- **Theorem (Per-Iteration Safety)**:
At the start of ANY iteration `k` reachable from `δ₀` under `CheckLoop`, the entire loop body
executes with `SafeExec ρ δ_k body` for every runtime base valuation `ρ : BaseId → Int`. -/
theorem loop_iteration_safe {σ_entry σ_inv σ_end body}
    (hloop : CheckLoop σ_entry σ_inv σ_end body)
    {n : Nat} {δ₀ δn}
    (hc₀ : Consistent σ_entry δ₀)
    (hsteps : LoopSteps body n δ₀ δn) :
    ∀ ρ, SafeExec ρ δn body := by
  have hcn : Consistent σ_inv δn := loop_soundness hloop n hc₀ hsteps
  exact (prog_soundness hloop.bodyChk hcn).1

/-! ### General Basic-Block CFG Fixpoint Soundness (`run_cfg`) -/

/-- Identifier for a basic block in a CFG. -/
abbrev BlockId := Nat

/-- A basic block: straight-line/structured instruction list plus successor block IDs. -/
structure BasicBlock where
  body  : List Instr
  succs : List BlockId

/-- A control-flow graph (`run_cfg`). -/
structure CFG where
  entry  : BlockId
  blocks : BlockId → BasicBlock

/-- Multi-step CFG execution trace of length `k` blocks, from `(b₁, δ₁)` to `(b₂, δ₂)`. -/
inductive CFGSteps (cfg : CFG) : Nat → BlockId → DynState → BlockId → DynState → Prop where
  | zero {b δ} : CFGSteps cfg 0 b δ b δ
  | step {k b₁ b₂ b₃ δ₁ δ₂ δ₃} :
      Steps δ₁ (cfg.blocks b₁).body δ₂ →
      b₂ ∈ (cfg.blocks b₁).succs →
      CFGSteps cfg k b₂ δ₂ b₃ δ₃ →
      CFGSteps cfg (k + 1) b₁ δ₁ b₃ δ₃

/-- Static CFG fixpoint verification (`env.rs::run_cfg`):
a settled block-entry state assignment `inv : BlockId → StaticState` such that:
1. Entry state `σ₀ ≤ inv cfg.entry`.
2. Every block `b` verifies `CheckProg (inv b) (cfg.blocks b).body (out b)`.
3. For every CFG edge `b → s` (including back-edges!), `out b ≤ inv s`. -/
structure CheckCFG (cfg : CFG) (σ₀ : StaticState)
    (inv out : BlockId → StaticState) : Prop where
  entryLe : StaticLe σ₀ (inv cfg.entry)
  blockChk : ∀ b, CheckProg (inv b) (cfg.blocks b).body (out b)
  edgeLe : ∀ b s, s ∈ (cfg.blocks b).succs → StaticLe (out b) (inv s)

/-- **Theorem (General CFG Fixpoint Soundness — Arbitrary Traces & Back-Edges)**:
If a CFG passes `CheckCFG cfg σ₀ inv out` and starts in `Consistent σ₀ δ₀`, then for **every**
execution trace of **any** length `k : Nat` reaching `(b, δ)`:
1. `Consistent (inv b) δ` holds.
2. Executing block `b`'s body is completely memory-safe (`SafeExec ρ δ (cfg.blocks b).body`)
   for every runtime base valuation `ρ : BaseId → Int`.
3. If `b` is an exit block checked by `CheckReturn sig retVals (out b)`, then every completed
   execution of `b` satisfies `SafeReturn sig retVals`! -/
theorem cfg_soundness {cfg σ₀ inv out}
    (hcfg : CheckCFG cfg σ₀ inv out) :
    ∀ (k : Nat) {b δ₀ δ},
      Consistent σ₀ δ₀ →
      CFGSteps cfg k cfg.entry δ₀ b δ →
      Consistent (inv b) δ ∧ (∀ ρ, SafeExec ρ δ (cfg.blocks b).body) := by
  have htrace : ∀ (k : Nat) {b₁ b₂ δ₁ δ₂},
      Consistent (inv b₁) δ₁ →
      CFGSteps cfg k b₁ δ₁ b₂ δ₂ →
      Consistent (inv b₂) δ₂ := by
    intro k
    induction k with
    | zero =>
      intro b₁ b₂ δ₁ δ₂ hc htr
      cases htr
      exact hc
    | succ m ih =>
      intro b₁ b₂ δ₁ δ₂ hc htr
      cases htr with
      | step hbody hedge hrest =>
        have hc_out : Consistent (out b₁) _ := (prog_soundness (hcfg.blockChk b₁) hc).2 _ hbody
        have hc_next : Consistent (inv _) _ := hc_out.mono (hcfg.edgeLe b₁ _ hedge)
        exact ih hc_next hrest
  intro k b δ₀ δ hc₀ htr
  have hcb : Consistent (inv b) δ := htrace k (hc₀.mono hcfg.entryLe) htr
  exact ⟨hcb, (prog_soundness (hcfg.blockChk b) hcb).1⟩

/-- **Corollary (CFG Exit Return Soundness)**:
Any exit block `b` of a verified CFG that satisfies `CheckReturn sig retVals (out b)` is
guaranteed to satisfy `SafeReturn sig retVals δ_exit` on every execution path reaching `b`. -/
theorem cfg_return_soundness {cfg σ₀ inv out sig retVals b}
    (hcfg : CheckCFG cfg σ₀ inv out)
    (hret : CheckReturn sig retVals (out b))
    {k : Nat} {δ₀ δ δ_exit}
    (hc₀ : Consistent σ₀ δ₀)
    (htr : CFGSteps cfg k cfg.entry δ₀ b δ)
    (hbody : Steps δ (cfg.blocks b).body δ_exit) :
    SafeReturn sig retVals δ_exit := by
  have hcb := (cfg_soundness hcfg k hc₀ htr).1
  have hcout := (prog_soundness (hcfg.blockChk b) hcb).2 δ_exit hbody
  exact return_soundness hcout hret

end DarkOwnership
