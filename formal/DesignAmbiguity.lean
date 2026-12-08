import Init

/-! Target ambiguity under an experiment. Lean 4.19, standard library only.
    C can be the subtype of feasible kinetic, path and calibration tuples.
    IsWidth uses the least-upper-bound property, independent of how a
    supremum is computed. Instantiate le with the real order. -/
namespace DesignAmbiguity

variable {C S Q Y Z : Type}

def UpperGap (le : S → S → Prop) (close : C → C → Prop)
    (gap : C → C → S) (b : S) : Prop :=
  ∀ x y, close x y → le (gap x y) b

def IsWidth (le : S → S → Prop) (close : C → C → Prop)
    (gap : C → C → S) (w : S) : Prop :=
  UpperGap le close gap w ∧ ∀ b, UpperGap le close gap b → le w b

/-- Any design whose indistinguishable pairs form a subset weakly reduces width. -/
theorem width_antitone {le : S → S → Prop} {baseline added : C → C → Prop}
    {gap : C → C → S} {w₀ w₁ : S}
    (refines : ∀ x y, added x y → baseline x y)
    (h₀ : IsWidth le baseline gap w₀) (h₁ : IsWidth le added gap w₁) :
    le w₁ w₀ :=
  h₁.2 w₀ (fun x y h => h₀.1 x y (refines x y h))

/-- Holds for nonlinear outputs, arbitrary feasible candidates and any target. -/
theorem zero_width_iff {le : S → S → Prop} {gap : C → C → S}
    {w zero : S} (target : C → Q) (read : C → Y)
    (bottom : ∀ s, le zero s)
    (antisymm : ∀ {s t}, le s t → le t s → s = t)
    (zeroGap : ∀ x y, le (gap x y) zero ↔ target x = target y)
    (hw : IsWidth le (fun x y => read x = read y) gap w) :
    w = zero ↔ ∀ x y, read x = read y → target x = target y := by
  constructor
  · intro h x y hr
    exact (zeroGap x y).1 (h ▸ hw.1 x y hr)
  · intro h
    exact antisymm (hw.2 zero (fun x y hr => (zeroGap x y).2 (h x y hr))) (bottom w)

/-- A predictor determined by the existing readings cannot separate exact pairs. -/
theorem redundant_channel (read : C → Y) (post : Y → Z) (x y : C) :
    (read x, post (read x)) = (read y, post (read y)) ↔ read x = read y := by
  constructor
  · exact fun h => congrArg Prod.fst h
  · intro h
    rw [h]

/-- A setting can encode the timestamp, response kernel and exposure of one channel.
    The comparison may be equality or a fixed per-reading tolerance. -/
def ScheduleMatch {Channel : Type} {Setting : Channel → Type} {Slot : Channel → Type}
    (atSetting : (j : Channel) → Setting j → C → C → Prop)
    (settings : (j : Channel) → Slot j → Setting j) (x y : C) : Prop :=
  ∀ j i, atSetting j (settings j i) x y

/-- If a new design retains every old channel setting with its original comparison,
    any pair accepted by the new design was accepted by the old one. No common
    clock or uniform spacing is required. This supplies the premise of width_antitone. -/
theorem retained_settings_refine {Channel : Type} {Setting Old New : Channel → Type}
    (atSetting : (j : Channel) → Setting j → C → C → Prop)
    (base : (j : Channel) → Old j → Setting j) (more : (j : Channel) → New j → Setting j)
    (keep : (j : Channel) → Old j → New j) (same : ∀ j i, more j (keep j i) = base j i)
    (x y : C) (h : ScheduleMatch atSetting more x y) : ScheduleMatch atSetting base x y := by
  intro j i
  rw [← same j i]
  exact h j (keep j i)

/-- Table 1 orientations, six independent stationary adsorbate balances written
    as equalities of signed net fluxes. Scalars have involutive negation and
    cancellable doubling, as real fluxes do. No kinetic law is assumed. -/
theorem rwgs_stationary_net_rates {S : Type} [Neg S] [Add S]
    (negNeg : ∀ a : S, -(-a) = a)
    (doubleInj : ∀ a b : S, a + a = b + b → a = b)
    (r₁ r₂ r₃ r₄ r₅ r₆ r₇ : S) :
    (r₁ = r₅ ∧ r₂ + r₂ = (-r₆) + (-r₇) ∧ r₃ = -r₅ ∧ r₄ = r₆ ∧ r₇ = -r₅ ∧ r₆ = r₇) ↔
    (r₁ = r₅ ∧ r₂ = r₅ ∧ r₃ = -r₅ ∧ r₄ = -r₅ ∧ r₆ = -r₅ ∧ r₇ = -r₅) := by
  constructor
  · intro ⟨h₁, h₂, h₃, h₄, h₇, h₆⟩
    have h₆' := h₆.trans h₇
    rw [h₆', h₇, negNeg] at h₂
    exact ⟨h₁, doubleInj _ _ h₂, h₃, h₄.trans h₆', h₆', h₇⟩
  · intro ⟨h₁, h₂, h₃, h₄, h₆, h₇⟩
    refine ⟨h₁, ?_, h₃, h₄.trans h₆.symm, h₇, h₆.trans h₇.symm⟩
    rw [h₂, h₆, h₇, negNeg]

/-- Equal net flux written without subtraction: f + g' = g + f'. Adding the
    same exchange to forward and reverse flux leaves this balance invariant. -/
theorem equal_net_after_exchange {S : Type} [Add S]
    (assoc : ∀ a b c : S, (a + b) + c = a + (b + c))
    (comm : ∀ a b : S, a + b = b + a) (f g extra : S) :
    f + (g + extra) = g + (f + extra) := by
  rw [← assoc, comm f g, assoc]

end DesignAmbiguity
