//! Deterministic lexical, structural, polarity, and role-provenance eligibility
//! verification (`OPP-20`).
//!
//! Ensures retrieved and compiled evidence satisfies the query's qualifying condition
//! rather than merely sharing topical vocabulary:
//! - Confirmed/attended/occurred events vs proposed/tentative/cancelled events.
//! - Paid/completed/spent expenses vs estimated/quoted/cancelled expenses.
//! - Purchased/owned products vs considered/wishlisted/unbought products.
//! - User-authored statements/preferences vs assistant suggestions. Hard
//!   `RoleCondition` verification requires structured `episodes.role` provenance
//!   (`facts.episode_id -> episodes.id`, zero schema migration). Inline speaker
//!   labels only inform `inferred_role` display and soft preference ranking when
//!   structured `episodes.role` is absent.
//! - Qualifying affirmative outcome vs negated/counter-polar outcome (e.g., poker hands
//!   reaching showdown vs pre-flop/uncontested folds with `does not show` / `did not show`).
//! - Current/active state vs explicitly deprecated/superseded records.
//!
//! Key invariants:
//! 1. Request-clause scoping: declarative backstory sentences (`"I canceled my subscription."`)
//!    and hypothetical modals (`"might have purchased"`) never trigger filtering.
//! 2. Bipolar/comparative guard: queries asking for BOTH poles (`"Which events actually
//!    happened and which ones failed?"`) never disqualify either pole.
//! 3. Epistemic 3-state verification (`Verified`, `Neutral`, `Disqualified`): partial or
//!    neutral records lacking markers are never falsely treated as negative, and multi-record
//!    chunks carrying at least one qualifying instance are preserved.
//! 4. Honest shortfall: when fewer qualifying records exist than budget permits (or zero
//!    exist), counter-polar records never pad the remaining budget.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventCondition {
    ConfirmedOccurred,
    ProposedOrCancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpenseCondition {
    PaidCompleted,
    EstimatedOrCancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProductCondition {
    PurchasedOwned,
    ConsideredOrUnbought,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoleCondition {
    UserAuthored,
    AssistantAuthored,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutcomeCondition {
    pub canonical_term: String,
    pub root_stem: String,
    pub expect_affirmative: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryEligibilitySpec {
    pub event: Option<EventCondition>,
    pub expense: Option<ExpenseCondition>,
    pub product: Option<ProductCondition>,
    pub role: Option<RoleCondition>,
    pub outcome: Option<OutcomeCondition>,
    pub require_current_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EligibilityVerdict {
    /// Candidate explicitly satisfies the active qualifying condition(s).
    Verified,
    /// Candidate neither explicitly proves nor refutes the condition (e.g., partial chunk).
    Neutral,
    /// Candidate explicitly violates/negates an active condition with zero qualifying instance.
    Disqualified(&'static str),
}

impl QueryEligibilitySpec {
    pub fn is_empty(&self) -> bool {
        self.event.is_none()
            && self.expense.is_none()
            && self.product.is_none()
            && self.role.is_none()
            && self.outcome.is_none()
            && !self.require_current_only
    }

    /// Extract active unipolar eligibility requirements from interrogative and imperative
    /// request clauses while ignoring narrative backstory and bipolar comparisons.
    pub fn from_query(query: &str, as_of_present: bool) -> Self {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Self::default();
        }
        let req_clauses = extract_request_clauses(trimmed);
        if req_clauses.is_empty() {
            return Self::default();
        }
        let req_joined = req_clauses.join(" ; ");
        let full_lower = collapse_lower(trimmed);

        // 1. Event status (Confirmed/Attended vs Proposed/Tentative/Cancelled)
        let ev_pos = contains_any_unmodulated(&req_joined, EVENT_CONFIRMED_QUERY_CUES);
        let ev_neg = contains_any_unmodulated(&req_joined, EVENT_PROPOSED_CANCELLED_QUERY_CUES)
            || (ev_pos && contains_any(&full_lower, EVENT_COMPARATIVE_NEG_CUES));
        let event = match (ev_pos, ev_neg) {
            (true, false) => Some(EventCondition::ConfirmedOccurred),
            (false, true) => Some(EventCondition::ProposedOrCancelled),
            _ => None,
        };

        // 2. Expense status (Paid/Spent/Completed vs Estimated/Quoted/Cancelled)
        let exp_pos = contains_any_unmodulated(&req_joined, EXPENSE_PAID_QUERY_CUES);
        let exp_neg = contains_any_unmodulated(&req_joined, EXPENSE_ESTIMATE_QUERY_CUES)
            || (exp_pos && contains_any(&full_lower, EXPENSE_COMPARATIVE_NEG_CUES));
        let expense = match (exp_pos, exp_neg) {
            (true, false) => Some(ExpenseCondition::PaidCompleted),
            (false, true) => Some(ExpenseCondition::EstimatedOrCancelled),
            _ => None,
        };

        // 3. Product status (Purchased/Bought vs Considered/Wishlisted/Unbought)
        let prod_pos = contains_any_unmodulated(&req_joined, PRODUCT_PURCHASED_QUERY_CUES);
        let prod_neg = contains_any_unmodulated(&req_joined, PRODUCT_CONSIDERED_QUERY_CUES)
            || (prod_pos && contains_any(&full_lower, PRODUCT_COMPARATIVE_NEG_CUES));
        let product = match (prod_pos, prod_neg) {
            (true, false) => Some(ProductCondition::PurchasedOwned),
            (false, true) => Some(ProductCondition::ConsideredOrUnbought),
            _ => None,
        };

        // 4. Role provenance (User statements/preferences vs Assistant suggestions)
        let explicit_not_assistant = contains_any(
            &req_joined,
            &[
                "not assistant",
                "not what you suggested",
                "not your suggestion",
                "not your recommendation",
                "exclude assistant",
                "excluding assistant",
                "user only",
                "only user",
            ],
        );
        let seeks_or_allows_assistant = !explicit_not_assistant
            && contains_word_or_phrase(&req_joined, ASSISTANT_ALLOWING_QUERY_CUES);
        let asks_user_authored = explicit_not_assistant
            || (!seeks_or_allows_assistant
                && contains_any_unmodulated(&req_joined, USER_AUTHORED_QUERY_CUES));
        let asks_assistant_only = !explicit_not_assistant
            && contains_any_unmodulated(&req_joined, ASSISTANT_ONLY_QUERY_CUES);
        let role = match (asks_user_authored, asks_assistant_only) {
            (true, false) => Some(RoleCondition::UserAuthored),
            (false, true) => Some(RoleCondition::AssistantAuthored),
            _ => None,
        };

        // 5. General outcome polarity (e.g., "hands that went to showdown", "deployments that succeeded")
        let outcome = extract_outcome_condition(&req_clauses, &full_lower);

        // 6. Current vs superseded/deprecated knowledge
        let asks_historical = as_of_present
            || contains_word_or_phrase(
                &full_lower,
                &[
                    "previous",
                    "previously",
                    "former",
                    "formerly",
                    "historical",
                    "history",
                    "original",
                    "originally",
                    "deprecated",
                    "superseded",
                    "obsolete",
                    "retired",
                    "used to",
                    "evolution",
                    "trajectory",
                    "shift",
                    "changed from",
                    "before",
                ],
            );
        let asks_current = !asks_historical
            && contains_word_or_phrase(
                &req_joined,
                &[
                    "current",
                    "currently",
                    "active",
                    "latest",
                    "presently",
                    "right now",
                    "up to date",
                ],
            );

        Self {
            event,
            expense,
            product,
            role,
            outcome,
            require_current_only: asks_current,
        }
    }
}

/// Evaluate a candidate record's text and optional episode role provenance against `spec`.
pub fn evaluate_candidate_eligibility(
    spec: &QueryEligibilitySpec,
    text: &str,
    source_role: Option<&str>,
) -> EligibilityVerdict {
    if spec.is_empty() {
        return EligibilityVerdict::Neutral;
    }
    let lower = collapse_lower(text);
    if lower.is_empty() {
        return EligibilityVerdict::Neutral;
    }

    let mut any_verified = false;

    // 1. Hard role provenance verification requires structured `episodes.role`.
    // Inline speaker labels may never establish trusted authorship on the hard gate.
    if let Some(role_cond) = spec.role {
        let structured_role = resolve_structured_role(source_role);
        match role_cond {
            RoleCondition::UserAuthored => match structured_role {
                EffectiveRole::User => {
                    any_verified = true;
                }
                EffectiveRole::Assistant => {
                    // Preserve assistant turns only if they explicitly quote back a user statement
                    // AND do not purely pitch new assistant recommendations.
                    let quotes_user = contains_any(
                        &lower,
                        &[
                            "you mentioned that you",
                            "you stated that you",
                            "you told me you",
                            "you said you prefer",
                        ],
                    );
                    if !quotes_user || contains_any(&lower, ASSISTANT_SUGGESTION_BODY_CUES) {
                        return EligibilityVerdict::Disqualified("ineligible_role");
                    }
                }
                EffectiveRole::Mixed | EffectiveRole::Unknown => {
                    // If structured role is absent or non-authoritative, still disqualify
                    // unambiguous assistant suggestion boilerplate, otherwise stay neutral.
                    if starts_with_assistant_suggestion_boilerplate(&lower) {
                        return EligibilityVerdict::Disqualified("ineligible_role");
                    }
                }
            },
            RoleCondition::AssistantAuthored => match structured_role {
                EffectiveRole::Assistant => {
                    any_verified = true;
                }
                EffectiveRole::User => {
                    return EligibilityVerdict::Disqualified("ineligible_role");
                }
                EffectiveRole::Mixed | EffectiveRole::Unknown => {}
            },
        }
    }

    // 2. Current vs superseded/deprecated verification.
    if spec.require_current_only {
        let has_active_transition = contains_any(
            &lower,
            &[
                "updated to",
                "switched to",
                "moved to",
                "migrated to",
                "replaced by",
                "replaced with",
                "changed to",
                "now uses",
                "now runs",
                "is now ",
                "currently ",
                "status: active",
                "[active]",
            ],
        );
        let has_explicit_obsolete = contains_any(
            &lower,
            &[
                "[deprecated]",
                "(deprecated)",
                "[superseded]",
                "(superseded)",
                "[obsolete]",
                "(obsolete)",
                "status: deprecated",
                "status: superseded",
                "status: obsolete",
                "status: retired",
                "is no longer active",
                "no longer in use",
                "has been deprecated",
                "has been decommissioned",
                "was decommissioned",
            ],
        );
        if has_explicit_obsolete && !has_active_transition {
            return EligibilityVerdict::Disqualified("superseded");
        }
        if has_active_transition {
            any_verified = true;
        }
    }

    // 3. Event status verification (Confirmed/Attended vs Proposed/Tentative/Cancelled).
    if let Some(ev_cond) = spec.event {
        let (has_confirmed, has_prop_or_cancel) = classify_event_polarity(&lower);
        match ev_cond {
            EventCondition::ConfirmedOccurred => {
                if has_confirmed && !is_globally_cancelled_override(&lower) {
                    any_verified = true;
                } else if has_prop_or_cancel {
                    return EligibilityVerdict::Disqualified("ineligible_condition");
                }
            }
            EventCondition::ProposedOrCancelled => {
                if has_prop_or_cancel {
                    any_verified = true;
                } else if has_confirmed {
                    return EligibilityVerdict::Disqualified("ineligible_condition");
                }
            }
        }
    }

    // 4. Expense status verification (Paid/Completed vs Estimated/Quoted/Cancelled).
    if let Some(exp_cond) = spec.expense {
        let (has_paid, has_est_or_cancel) = classify_expense_polarity(&lower);
        match exp_cond {
            ExpenseCondition::PaidCompleted => {
                if has_paid && !is_voided_or_refunded_override(&lower) {
                    any_verified = true;
                } else if has_est_or_cancel {
                    return EligibilityVerdict::Disqualified("ineligible_condition");
                }
            }
            ExpenseCondition::EstimatedOrCancelled => {
                if has_est_or_cancel {
                    any_verified = true;
                } else if has_paid {
                    return EligibilityVerdict::Disqualified("ineligible_condition");
                }
            }
        }
    }

    // 5. Product status verification (Purchased/Owned vs Considered/Wishlisted/Unbought).
    if let Some(prod_cond) = spec.product {
        let (has_purchased, has_considered_only) = classify_product_polarity(&lower);
        match prod_cond {
            ProductCondition::PurchasedOwned => {
                if has_purchased && !is_order_cancelled_override(&lower) {
                    any_verified = true;
                } else if has_considered_only {
                    return EligibilityVerdict::Disqualified("ineligible_condition");
                }
            }
            ProductCondition::ConsideredOrUnbought => {
                if has_considered_only {
                    any_verified = true;
                } else if has_purchased {
                    return EligibilityVerdict::Disqualified("ineligible_condition");
                }
            }
        }
    }

    // 6. General outcome polarity verification (e.g., showdown vs fold/did-not-show,
    //    succeeded vs failed/rolled-back, passed vs failed).
    if let Some(ref out_cond) = spec.outcome {
        let (has_aff, has_neg) = classify_outcome_polarity(text, &lower, out_cond);
        if out_cond.expect_affirmative {
            if has_aff {
                any_verified = true;
            } else if has_neg {
                return EligibilityVerdict::Disqualified("ineligible_condition");
            }
        } else if has_neg {
            any_verified = true;
        } else if has_aff {
            return EligibilityVerdict::Disqualified("ineligible_condition");
        }
    }

    if any_verified {
        EligibilityVerdict::Verified
    } else {
        EligibilityVerdict::Neutral
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EffectiveRole {
    User,
    Assistant,
    Mixed,
    Unknown,
}

impl EffectiveRole {
    pub(crate) fn label(self) -> Option<&'static str> {
        match self {
            Self::User => Some("user"),
            Self::Assistant => Some("assistant"),
            Self::Mixed => Some("mixed"),
            Self::Unknown => None,
        }
    }
}

/// Resolve only trusted structured provenance from `episodes.role`.
/// Returns `EffectiveRole::Unknown` for absent, empty, or non-conversational roles
/// (`tool`, `system`, etc.) so inline body text can never spoof authorship.
pub(crate) fn resolve_structured_role(source_role: Option<&str>) -> EffectiveRole {
    let Some(r) = source_role.map(str::trim).filter(|s| !s.is_empty()) else {
        return EffectiveRole::Unknown;
    };
    if r.eq_ignore_ascii_case("user") || r.eq_ignore_ascii_case("human") {
        EffectiveRole::User
    } else if r.eq_ignore_ascii_case("assistant")
        || r.eq_ignore_ascii_case("ai")
        || r.eq_ignore_ascii_case("model")
    {
        EffectiveRole::Assistant
    } else {
        EffectiveRole::Unknown
    }
}

/// Resolve role for display (`SelectedItem.inferred_role`) and soft ranking only.
/// Structured `source_role` always takes precedence over inline speaker labels.
pub(crate) fn resolve_effective_role(source_role: Option<&str>, text: &str) -> EffectiveRole {
    if source_role.is_some_and(|s| !s.trim().is_empty()) {
        return resolve_structured_role(source_role);
    }
    let mut role = EffectiveRole::Unknown;
    // A single stored line can contain several turns, with a title or timestamp
    // before the first label. Require a boundary to avoid matching "superuser:".
    for token in text.split(|c: char| c.is_whitespace() || matches!(c, ']' | '[' | '|' | ';')) {
        let Some((label, _)) = token.split_once(':') else {
            continue;
        };
        let speaker = if label.eq_ignore_ascii_case("user") || label.eq_ignore_ascii_case("human") {
            EffectiveRole::User
        } else if label.eq_ignore_ascii_case("assistant") || label.eq_ignore_ascii_case("ai") {
            EffectiveRole::Assistant
        } else {
            continue;
        };
        if role != EffectiveRole::Unknown && role != speaker {
            return EffectiveRole::Mixed;
        }
        role = speaker;
    }
    role
}

const PERSONAL_PREFERENCE_CUES: &[&str] = &[
    "my preference", "my preferences", "my personal preferences", "my preferred",
    "my constraints", "my personal constraints", "my restrictions", "my requirements",
    "my dietary restrictions", "my dietary constraints", "my allergies", "my needs",
    "my budget", "my taste", "my tastes", "my favorite", "my favourite",
    "i prefer", "i like", "i dislike", "i avoid", "i can't", "i cannot",
    "i'm allergic", "i am allergic", "i don't like", "i do not like",
];

const ASSISTANT_RECALL_CUES: &[&str] = &[
    "did you recommend", "did you suggest", "did you advise",
    "did you previously recommend", "did you previously suggest", "did you previously advise",
    "you recommended", "you suggested", "you advised",
    "your previous recommendation", "your previous recommendations",
    "your previous suggestion", "your previous suggestions", "your previous advice",
];

// Soft authority is independent of the hard UserAuthored eligibility gate.
// Asking for a new suggestion can still require honoring the user's constraints.
pub(crate) fn prefers_user_evidence(query: &str) -> bool {
    let lower = collapse_lower(query);
    if contains_word_or_phrase(&lower, ASSISTANT_ONLY_QUERY_CUES)
        || contains_word_or_phrase(&lower, ASSISTANT_RECALL_CUES)
    {
        return false;
    }
    contains_word_or_phrase(&lower, PERSONAL_PREFERENCE_CUES)
        || contains_word_or_phrase(&lower, &["i should avoid", "should i avoid", "i need to avoid"])
        || (contains_word_or_phrase(&lower, &["recommend", "suggest", "recommendations", "suggestions"])
            && contains_word_or_phrase(&lower, &["me", "for my", "should i"]))
}

pub(crate) fn states_preference_or_constraint(text: &str) -> bool {
    let lower = collapse_lower(text);
    contains_word_or_phrase(&lower, PERSONAL_PREFERENCE_CUES)
        || contains_word_or_phrase(&lower, &[
            "i love", "i hate", "i want", "i don't want", "i enjoy", "i'd rather",
            "i don't eat", "i don't drink", "i need", "i must", "i only", "i have to avoid",
            "i'm vegan", "i'm vegetarian", "i am vegan", "i am vegetarian",
        ])
}

fn collapse_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let c = if ch == '\u{2019}' || ch == '\u{2018}' {
            '\''
        } else {
            ch.to_ascii_lowercase()
        };
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn extract_request_clauses(query: &str) -> Vec<String> {
    // Strip embedded statistics tables/lists pasted after a question (e.g. prior_turns context)
    // when locating request clauses, while keeping every question or imperative instruction clause.
    let mut clauses = Vec::new();
    for raw_line in query.lines() {
        let line_trim = raw_line.trim();
        if line_trim.is_empty()
            || line_trim.starts_with("- **")
            || line_trim.starts_with("* **")
        {
            continue;
        }
        // Skip numbered answer lists like "1. Hand #2535200281"
        if line_trim
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
            && line_trim.contains(". ")
            && !line_trim.contains('?')
        {
            let prefix = line_trim.split_once(". ").map(|(a, _)| a).unwrap_or("");
            if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
        }

        let mut start = 0usize;
        let bytes = line_trim.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if matches!(b, b'.' | b'?' | b'!') {
                let seg = line_trim[start..=i].trim();
                start = i + 1;
                if is_interrogative_or_imperative_clause(seg) {
                    clauses.push(collapse_lower(seg));
                }
            }
        }
        if start < line_trim.len() {
            let tail = line_trim[start..].trim();
            if is_interrogative_or_imperative_clause(tail) {
                clauses.push(collapse_lower(tail));
            }
        }
    }
    clauses
}

fn is_interrogative_or_imperative_clause(clause: &str) -> bool {
    if clause.is_empty() {
        return false;
    }
    if clause.ends_with('?') {
        return true;
    }
    let low = collapse_lower(clause);
    const REQUEST_CUES: &[&str] = &[
        "which ",
        "what ",
        "who ",
        "when ",
        "where ",
        "how much",
        "how many",
        "list ",
        "show ",
        "find ",
        "give me",
        "give ",
        "pick ",
        "select ",
        "identify ",
        "tell me",
        "summarize ",
        "reference specific",
        "from those ",
        "from the ",
        "among the ",
        "only ",
        "filter to ",
        "restrict to ",
        "could you ",
        "can you ",
        "please ",
    ];
    contains_any(&low, REQUEST_CUES)
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn contains_word_or_phrase(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| find_bounded_phrase(haystack, needle).is_some())
}

fn find_bounded_phrase(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut from = 0usize;
    while from + nlen <= bytes.len() {
        let rel = haystack[from..].find(needle)?;
        let idx = from + rel;
        let end = idx + nlen;
        let left_ok = idx == 0 || !is_word_byte(bytes[idx - 1]);
        let right_ok = end == bytes.len() || !is_word_byte(bytes[end]);
        if left_ok && right_ok {
            return Some(idx);
        }
        from = idx + 1;
    }
    None
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Match any phrase in `needles` provided it is not immediately governed by a hypothetical
/// modal such as `"might have"`, `"could have"`, `"would have"`, or `"if i"`.
fn contains_any_unmodulated(haystack: &str, needles: &[&str]) -> bool {
    const HYPOTHETICAL_PREFIXES: &[&str] = &[
        "might have ",
        "could have ",
        "would have ",
        "may have ",
        "if i ",
        "whether i ",
        "suppose i ",
    ];
    for needle in needles {
        if let Some(idx) = find_bounded_phrase(haystack, needle) {
            let before = &haystack[..idx];
            if HYPOTHETICAL_PREFIXES.iter().any(|p| before.ends_with(p)) {
                continue;
            }
            return true;
        }
    }
    false
}

const EVENT_CONFIRMED_QUERY_CUES: &[&str] = &[
    "confirmed meeting",
    "confirmed meetings",
    "confirmed event",
    "confirmed events",
    "confirmed appointment",
    "confirmed appointments",
    "confirmed reservation",
    "confirmed reservations",
    "confirmed booking",
    "confirmed bookings",
    "events that actually happened",
    "events actually happened",
    "meetings that actually happened",
    "meetings that took place",
    "events that took place",
    "meetings i attended",
    "meetings did i attend",
    "meetings have i attended",
    "events i attended",
    "events did i attend",
    "events have i attended",
    "conferences i attended",
    "appointments i attended",
    "actually attended",
    "completed appointments",
    "completed meetings",
    "finalized schedule",
    "finalized events",
];

const EVENT_PROPOSED_CANCELLED_QUERY_CUES: &[&str] = &[
    "cancelled meeting",
    "cancelled meetings",
    "canceled meeting",
    "canceled meetings",
    "cancelled event",
    "cancelled events",
    "canceled event",
    "canceled events",
    "cancelled appointment",
    "canceled appointment",
    "proposed meeting",
    "proposed meetings",
    "proposed event",
    "proposed events",
    "tentative meeting",
    "tentative meetings",
    "tentative event",
    "tentative events",
    "postponed meeting",
    "postponed meetings",
    "events that failed",
    "which ones failed",
    "meetings that fell through",
];

const EVENT_COMPARATIVE_NEG_CUES: &[&str] = &[
    "which ones failed",
    "or cancelled",
    "or canceled",
    "vs cancelled",
    "vs canceled",
    "and cancelled",
    "and canceled",
    "or tentative",
    "vs tentative",
    "or proposed",
    "vs proposed",
];

const EXPENSE_PAID_QUERY_CUES: &[&str] = &[
    "paid invoice",
    "paid invoices",
    "paid expense",
    "paid expenses",
    "paid bill",
    "paid bills",
    "paid order",
    "paid orders",
    "completed order",
    "completed orders",
    "settled invoice",
    "settled invoices",
    "actual expenses",
    "money have i spent",
    "money did i spend",
    "total money have i spent",
    "total spent",
    "how much did i pay",
    "how much have i paid",
    "how much did i spend",
    "how much have i spent",
    "amount i paid",
    "charges i paid",
    "expenses i paid",
];

const EXPENSE_ESTIMATE_QUERY_CUES: &[&str] = &[
    "estimated cost",
    "estimated costs",
    "estimated expense",
    "estimated expenses",
    "price estimate",
    "price estimates",
    "cost estimate",
    "cost estimates",
    "quoted price",
    "quoted cost",
    "draft quote",
    "draft quotes",
    "unpaid invoice",
    "unpaid invoices",
    "cancelled order",
    "cancelled orders",
    "canceled order",
    "canceled orders",
];

const EXPENSE_COMPARATIVE_NEG_CUES: &[&str] = &[
    "vs estimate",
    "or estimate",
    "and estimate",
    "vs quoted",
    "or quoted",
    "or unpaid",
    "vs unpaid",
    "or cancelled",
    "or canceled",
];

const PRODUCT_PURCHASED_QUERY_CUES: &[&str] = &[
    "products i purchased",
    "products did i purchase",
    "products have i purchased",
    "items i purchased",
    "items did i purchase",
    "items have i purchased",
    "products i bought",
    "products did i buy",
    "products have i bought",
    "items i bought",
    "items did i buy",
    "items have i bought",
    "gear i bought",
    "gear did i buy",
    "what did i buy",
    "what have i bought",
    "what did i purchase",
    "what have i purchased",
    "purchased products",
    "purchased items",
];

const PRODUCT_CONSIDERED_QUERY_CUES: &[&str] = &[
    "products i considered",
    "items i considered",
    "considered buying",
    "considering buying",
    "thinking of buying",
    "thinking about buying",
    "wishlist",
    "did not buy",
    "decided against buying",
];

const PRODUCT_COMPARATIVE_NEG_CUES: &[&str] = &[
    "or considered",
    "vs considered",
    "and considered",
    "or browsed",
    "or wishlist",
];

const ASSISTANT_ALLOWING_QUERY_CUES: &[&str] = &[
    "you",
    "your",
    "assistant",
    "recommend",
    "recommendations",
    "recommended",
    "suggest",
    "suggestions",
    "suggested",
    "advise",
    "advice",
    "ideas",
    "tips",
    "itinerary",
];

const USER_AUTHORED_QUERY_CUES: &[&str] = &[
    "preferences did i state",
    "preferences have i stated",
    "preference did i state",
    "my stated preference",
    "my stated preferences",
    "what do i prefer",
    "what are my preferences",
    "what is my preference",
    "my dietary restrictions",
    "my own preference",
    "my own preferences",
    "user preferences",
    "statements did i make",
    "facts did i state",
    "what did i say i prefer",
    "what did i say i like",
];

const ASSISTANT_ONLY_QUERY_CUES: &[&str] = &[
    "what did the assistant suggest",
    "what did the assistant recommend",
    "assistant suggestions only",
    "assistant recommendations only",
];

const ASSISTANT_SUGGESTION_BODY_CUES: &[&str] = &[
    "here are some recommendations",
    "here are some top recommendations",
    "here are a few options",
    "here are some suggestions",
    "here are some ideas",
    "i'd recommend",
    "i recommend",
    "i suggest",
    "you might consider",
    "you could try",
    "consider trying",
];

fn starts_with_assistant_suggestion_boilerplate(lower: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "here are some recommendations",
        "here are some suggestions",
        "i'd be happy to recommend",
        "i'd be happy to suggest",
        "i recommend trying",
        "you might enjoy trying",
    ];
    PREFIXES.iter().any(|p| lower.starts_with(p))
}

fn classify_event_polarity(lower: &str) -> (bool, bool) {
    let has_cancel_or_tentative = contains_any(
        lower,
        &[
            "cancelled",
            "canceled",
            "called off",
            "postponed",
            "did not happen",
            "didn't happen",
            "never happened",
            "did not attend",
            "didn't attend",
            "could not attend",
            "couldn't attend",
            "could not make it",
            "couldn't make it",
            "fell through",
            "no-show",
            "status: cancelled",
            "status: canceled",
            "status: tentative",
            "status: proposed",
            "[cancelled]",
            "[canceled]",
            "[tentative]",
            "[proposed]",
            "tentatively scheduled",
            "tentative hold",
            "proposed meeting",
            "proposed date",
            "pending confirmation",
            "unconfirmed",
            "might meet",
            "thinking of scheduling",
            "penciled in",
        ],
    );
    let has_confirmed = contains_word_or_phrase(
        lower,
        &[
            "confirmed",
            "attended",
            "took place",
            "was held",
            "went ahead",
            "checked in",
            "joined the meeting",
            "joined the call",
            "met with",
            "completed the meeting",
            "status: confirmed",
            "status: attended",
            "status: completed",
        ],
    ) && !contains_any(
        lower,
        &[
            "not confirmed",
            "never confirmed",
            "unconfirmed",
            "not attended",
            "did not attend",
            "didn't attend",
        ],
    );
    (has_confirmed, has_cancel_or_tentative)
}

fn is_globally_cancelled_override(lower: &str) -> bool {
    // Example: "Previously confirmed meeting was later cancelled."
    contains_any(
        lower,
        &[
            "later cancelled",
            "later canceled",
            "subsequently cancelled",
            "subsequently canceled",
            "ended up cancelling",
            "ended up canceling",
            "was cancelled",
            "was canceled",
            "status: cancelled",
            "status: canceled",
        ],
    ) && !lower.contains("not cancelled")
        && !lower.contains("not canceled")
}

fn classify_expense_polarity(lower: &str) -> (bool, bool) {
    let has_est_or_cancel = contains_any(
        lower,
        &[
            "estimate only",
            "price estimate",
            "cost estimate",
            "estimated at",
            "estimated cost",
            "rough estimate",
            "ballpark estimate",
            "quoted at",
            "price quote",
            "draft quote",
            "pro forma",
            "projected cost",
            "would cost",
            "status: estimate",
            "status: quoted",
            "status: unpaid",
            "status: cancelled",
            "status: canceled",
            "status: void",
            "status: voided",
            "[estimate]",
            "[quoted]",
            "[unpaid]",
            "unpaid",
            "did not pay",
            "didn't pay",
            "never paid",
            "payment failed",
            "order cancelled",
            "order canceled",
            "cancelled order",
            "canceled order",
            "voided",
            "refunded in full",
        ],
    );
    let has_paid = (contains_word_or_phrase(
        lower,
        &[
            "paid",
            "settled",
            "charged",
            "billed",
            "reimbursed",
            "payment completed",
            "payment confirmed",
            "order completed",
            "receipt",
        ],
    ) || contains_any(
        lower,
        &[
            "cost me $",
            "spent $",
            "bought ",
            "purchased ",
            "status: paid",
            "status: completed",
            "[paid]",
        ],
    )) && !contains_any(
        lower,
        &[
            "not paid",
            "unpaid",
            "never paid",
            "did not pay",
            "didn't pay",
            "not charged",
            "never charged",
        ],
    );
    (has_paid, has_est_or_cancel)
}

fn is_voided_or_refunded_override(lower: &str) -> bool {
    contains_any(
        lower,
        &[
            "refunded in full",
            "later voided",
            "later cancelled",
            "later canceled",
            "payment failed",
            "charge reversed",
            "status: voided",
            "status: cancelled",
            "status: canceled",
        ],
    )
}

fn classify_product_polarity(lower: &str) -> (bool, bool) {
    let has_considered = contains_any(
        lower,
        &[
            "thinking about getting",
            "thinking of getting",
            "thinking about buying",
            "thinking of buying",
            "considering buying",
            "considering getting",
            "considering ordering",
            "looking into getting",
            "looking into buying",
            "might buy",
            "might order",
            "might get",
            "going to order",
            "going to buy",
            "plan to buy",
            "planning to buy",
            "plan to order",
            "planning to order",
            "on my wishlist",
            "wishlist",
            "on my radar",
            "browsing",
            "decided against buying",
            "did not buy",
            "didn't buy",
            "never bought",
            "did not purchase",
            "didn't purchase",
            "passed on buying",
            "status: wishlist",
            "status: considered",
            "status: cancelled",
            "status: canceled",
        ],
    );
    let has_purchased = contains_word_or_phrase(
        lower,
        &[
            "purchased",
            "bought",
            "acquired",
            "delivered",
        ],
    ) && !contains_any(
        lower,
        &[
            "not purchased",
            "never purchased",
            "did not purchase",
            "didn't purchase",
            "not bought",
            "never bought",
            "did not buy",
            "didn't buy",
            "almost bought",
            "nearly bought",
        ],
    ) || contains_any(
        lower,
        &[
            "order confirmed",
            "order completed",
            "picked up from",
            "status: purchased",
            "status: delivered",
        ],
    );
    (has_purchased, has_considered)
}

fn is_order_cancelled_override(lower: &str) -> bool {
    contains_any(
        lower,
        &[
            "cancelled the order",
            "canceled the order",
            "order was cancelled",
            "order was canceled",
            "returned for a refund",
            "status: cancelled",
            "status: canceled",
        ],
    )
}

const OUTCOME_LEXICON: &[&str] = &[
    "showdown", "settlement", "arbitration", "trial", "overtime", "playoffs", "finals",
    "production", "completion", "consensus", "quorum", "liquidation", "bankruptcy", "default",
    "closure",
];

fn extract_outcome_condition(
    req_clauses: &[String],
    full_lower: &str,
) -> Option<OutcomeCondition> {
    // Structural extraction of qualifying outcome predicates from request clauses:
    //   - "(that | where ... | which) (went to | reached | ended in | resulted in) <term>"
    //   - "(that | where ... | which) (did not go to | did not reach | never reached) <term>"
    //   - "illustrative <term> (hand|case|run|deployment|session|example)"
    //   - "(runs | builds | deployments | tests | jobs) that (succeeded | failed | passed)"
    const AFF_BRIDGES: &[&str] = &[
        "went to ",
        "go to ",
        "going to ",
        "reached ",
        "reaching ",
        "ended in ",
        "ending in ",
        "resulted in ",
    ];
    const NEG_BRIDGES: &[&str] = &[
        "did not go to ",
        "didn't go to ",
        "did not reach ",
        "didn't reach ",
        "never reached ",
        "never went to ",
        "without reaching ",
    ];

    let mut found: Option<(String, bool)> = None;

    for clause in req_clauses {
        for nb in NEG_BRIDGES {
            if let Some(idx) = clause.find(nb)
                && let Some(term) = parse_outcome_head(&clause[idx + nb.len()..])
            {
                found = Some((term, false));
                break;
            }
        }
        if found.is_some() {
            break;
        }
        for ab in AFF_BRIDGES {
            if let Some(idx) = clause.find(ab) {
                // Ensure not preceded by "not " or "never "
                let before = &clause[..idx];
                if before.ends_with("not ") || before.ends_with("never ") {
                    continue;
                }
                if let Some(term) = parse_outcome_head(&clause[idx + ab.len()..]) {
                    found = Some((term, true));
                    break;
                }
            }
        }
        if found.is_some() {
            break;
        }
        // Check "<noun> that (succeeded|failed|passed)"
        for (phrase, term, aff) in [
            ("that succeeded", "succeeded", true),
            ("which succeeded", "succeeded", true),
            ("that failed", "failed", true),
            ("which failed", "failed", true),
            ("that passed", "passed", true),
            ("which passed", "passed", true),
            ("that did not pass", "passed", false),
            ("that did not succeed", "succeeded", false),
        ] {
            if clause.contains(phrase) {
                found = Some((term.to_string(), aff));
                break;
            }
        }
        if found.is_some() {
            break;
        }
        let words: Vec<&str> = clause
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
            .filter(|word| !word.is_empty())
            .collect();
        for pair in words.windows(2) {
            let term = if pair[0] == "illustrative" {
                pair[1]
            } else if matches!(pair[1], "example" | "case") {
                pair[0]
            } else {
                continue;
            };
            if OUTCOME_LEXICON.contains(&term) {
                found = Some((term.to_string(), true));
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }

    let (canonical_term, expect_affirmative) = found?;

    // Bipolar check: if the query requests BOTH the outcome AND its negation/opposite, disable.
    if canonical_term == "showdown"
        && expect_affirmative
        && contains_any(
            full_lower,
            &[
                "or folded",
                "vs folded",
                "and folded",
                "did not go to showdown",
                "without showdown",
            ],
        )
    {
        return None;
    }
    if canonical_term == "succeeded"
        && contains_any(full_lower, &["and failed", "or failed", "vs failed", "which ones failed"])
    {
        return None;
    }
    if canonical_term == "failed"
        && contains_any(
            full_lower,
            &["and succeeded", "or succeeded", "vs succeeded", "and passed", "or passed", "vs passed"],
        )
    {
        return None;
    }

    let root_stem = derive_outcome_stem(&canonical_term);
    Some(OutcomeCondition {
        canonical_term,
        root_stem,
        expect_affirmative,
    })
}

fn parse_outcome_head(after_bridge: &str) -> Option<String> {
    let first = after_bridge
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
        .find(|w| !w.is_empty())?;
    const NON_OUTCOME_STOP: &[&str] = &[
        "the", "a", "an", "my", "our", "your", "their", "this", "that", "these", "those",
        "work", "school", "bed", "sleep", "college", "town", "city", "store", "shop",
        "hospital", "doctor",
    ];
    if first.len() < 4 || NON_OUTCOME_STOP.contains(&first) {
        return None;
    }
    // Accept genuine outcome/state nouns and participles.
    if OUTCOME_LEXICON.contains(&first) {
        return Some(first.to_string());
    }
    None
}

fn derive_outcome_stem(term: &str) -> String {
    match term {
        "showdown" => "show".to_string(),
        "succeeded" => "succeed".to_string(),
        "failed" => "fail".to_string(),
        "passed" => "pass".to_string(),
        "settlement" => "settl".to_string(),
        "completion" => "complet".to_string(),
        other => other.to_string(),
    }
}

fn classify_outcome_polarity(
    raw_text: &str,
    lower: &str,
    cond: &OutcomeCondition,
) -> (bool, bool) {
    // Evaluate per blank-line-separated sub-block so a multi-record chunk containing at least
    // one affirmative sub-record is always recognized as having an affirmative instance.
    let mut chunk_has_aff = false;
    let mut chunk_has_neg = false;

    for block in raw_text.split("\n\n") {
        let blk_low = collapse_lower(block);
        if blk_low.is_empty() {
            continue;
        }
        let (b_aff, b_neg) = classify_single_block_outcome(&blk_low, cond);
        if b_aff {
            chunk_has_aff = true;
        }
        if b_neg && !b_aff {
            chunk_has_neg = true;
        }
    }

    if !chunk_has_aff && !chunk_has_neg {
        return classify_single_block_outcome(lower, cond);
    }
    (chunk_has_aff, chunk_has_neg)
}

fn classify_single_block_outcome(blk_low: &str, cond: &OutcomeCondition) -> (bool, bool) {
    let term = cond.canonical_term.as_str();
    let stem = cond.root_stem.as_str();

    // 1. Check explicit negation of the outcome term or its stem:
    //    "(did not | does not | didn't | doesn't | never | without | failed to | not) <stem/term>"
    let neg_prefixes = [
        "did not ",
        "does not ",
        "didn't ",
        "doesn't ",
        "never ",
        "without ",
        "failed to ",
        "not ",
        "no ",
    ];
    let mut has_neg = false;
    for np in neg_prefixes {
        let p_term = format!("{np}{term}");
        let p_stem = format!("{np}{stem}");
        if blk_low.contains(&p_term) || find_bounded_phrase(blk_low, &p_stem).is_some() {
            has_neg = true;
            break;
        }
    }

    // Domain-general antonym / terminal-abort markers for standard outcome roots.
    has_neg |= match term {
        "showdown" => blk_low.contains("uncalled bet") && blk_low.contains("not show"),
        "succeeded" => contains_any(
            blk_low,
            &["status: failed", "rolled back", "deployment failed", "build failed", "aborted"],
        ),
        "failed" => contains_any(
            blk_low,
            &["status: passed", "status: succeeded", "0 failed", "all tests passed"],
        ),
        "passed" => contains_any(blk_low, &["status: failed", "test failed", "build failed"]),
        _ => false,
    };

    // 2. Check un-negated affirmative presence of the outcome or its verified inflections.
    let mut has_aff = has_unnegated_phrase(blk_low, term);
    if !has_aff {
        match term {
            "showdown" => {
                has_aff = has_unnegated_phrase(blk_low, "show down")
                    || has_unnegated_phrase(blk_low, "showed [")
                    || has_unnegated_phrase(blk_low, "shows [")
                    || has_unnegated_phrase(blk_low, "went to showdown");
            }
            "succeeded" => {
                has_aff = has_unnegated_phrase(blk_low, "succeeded")
                    || has_unnegated_phrase(blk_low, "status: succeeded")
                    || has_unnegated_phrase(blk_low, "deployed successfully")
                    || has_unnegated_phrase(blk_low, "completed successfully");
            }
            "failed" => {
                has_aff = !blk_low.contains("0 failed")
                    && (has_unnegated_phrase(blk_low, "failed")
                        || has_unnegated_phrase(blk_low, "failure")
                        || has_unnegated_phrase(blk_low, "error:"));
            }
            "passed" => {
                has_aff = has_unnegated_phrase(blk_low, "passed")
                    || has_unnegated_phrase(blk_low, "all tests passed");
            }
            "settlement" => {
                has_aff = has_unnegated_phrase(blk_low, "settled")
                    || has_unnegated_phrase(blk_low, "reached settlement");
            }
            _ => {}
        }
    }

    (has_aff, has_neg)
}

fn has_unnegated_phrase(haystack: &str, phrase: &str) -> bool {
    if phrase.is_empty() {
        return false;
    }
    let mut from = 0usize;
    while from + phrase.len() <= haystack.len() {
        let Some(rel) = haystack[from..].find(phrase) else {
            break;
        };
        let idx = from + rel;
        let before = haystack[..idx].trim_end();
        let negated = before.ends_with("not")
            || before.ends_with("never")
            || before.ends_with("no")
            || before.ends_with("without")
            || before.ends_with("didn't")
            || before.ends_with("doesn't")
            || before.ends_with("failed to");
        if !negated {
            return true;
        }
        from = idx + 1;
    }
    false
}
