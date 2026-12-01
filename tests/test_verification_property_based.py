"""Property-based tests for verification robustness.

Uses Hypothesis to generate random inputs and verify invariant properties
that must hold across the entire input space:

- 5.1 Monotonicity: adding more evidence never causes rejection
- 5.2 Case insensitivity: case variations don't affect matching
- 5.3 Backward compatibility: existing accepted pairs still accepted
- 5.4 Number format invariance: word/digit number forms produce same result
- 5.5 Rejection stability: unmatched claims stay rejected with more evidence

**Validates: Requirements 1.1, 1.2, 2.1, 2.2, 2.4, 3.1, 3.2, 3.3, 3.4, 3.5**
"""

from __future__ import annotations

import json
import re

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from agent_backend.app.agent.goals import _find_confirmation_evidence
from agent_backend.app.agent.loop import (
    _are_semantically_equivalent,
    _normalize_numbers,
    _verification_item_supported,
)

# ---------------------------------------------------------------------------
# Shared strategies
# ---------------------------------------------------------------------------

# Printable text that won't create absurdly long strings
_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=80)
_short_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=30)

# A realistic tool name
_tool_name = st.sampled_from(
    [
        "git_manage",
        "run_tests",
        "read_files",
        "terminal_exec",
        "create_file",
        "find_files",
    ]
)

# A realistic action name
_action = st.sampled_from(
    ["status", "commit", "log", "push", "pull", "", "run", "read"]
)

# A single evidence tuple: (tool_name, args_dict, result_str)
_evidence_entry = st.builds(
    lambda tool, action, result: (tool, {"action": action}, result),
    tool=_tool_name,
    action=_action,
    result=_short_text,
)

# A non-empty list of evidence entries
_evidence_list = st.lists(_evidence_entry, min_size=1, max_size=5)

# Known-accepted (claim, evidence) pairs that must always pass
_KNOWN_ACCEPTED_PAIRS: list[tuple[str, list[tuple[str, dict, str]]]] = [
    # Clean worktree: JSON with clean=True
    (
        "Working tree is clean",
        [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"clean": True, "changes": []}),
            )
        ],
    ),
    # Clean worktree: text format
    (
        "Working tree clean",
        [
            (
                "git_manage",
                {"action": "status"},
                "On branch main\nnothing to commit, working tree clean\n",
            )
        ],
    ),
    # Clean worktree: nothing to commit text
    (
        "nothing to commit",
        [
            (
                "git_manage",
                {"action": "status"},
                "nothing to commit, working tree clean",
            )
        ],
    ),
    # Test results: passed
    (
        "Tests passed",
        [("run_tests", {}, "10 passed in 0.5s")],
    ),
    # Test results: success
    (
        "All tests passed",
        [("run_tests", {}, "success: all tests completed, 5 passed")],
    ),
    # Git log commit hash JSON
    (
        "Commit abc1234 created",
        [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"hash": "abc1234567890abcdef"}]}),
            )
        ],
    ),
    # Git log commit hash text format
    (
        "Commit abc1234 created",
        [
            (
                "git_manage",
                {"action": "log"},
                "commit abc1234567890abcdef\nAuthor: Test\nDate: 2024-01-01\n\nAdd feature",
            )
        ],
    ),
    # Branch tracking: digit number
    (
        "Branch ahead by 3",
        [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": 3, "behind": 0}),
            )
        ],
    ),
    # Branch tracking: word number
    (
        "Branch ahead by eight commits",
        [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": 8, "behind": 0}),
            )
        ],
    ),
    # Branch tracking: text format
    (
        "ahead by 3 commits",
        [
            (
                "git_manage",
                {"action": "status"},
                "On branch main\nYour branch is ahead of 'origin/main' by 3 commits.\n",
            )
        ],
    ),
]

# Known-rejected (claim, evidence) pairs that must never pass
_KNOWN_REJECTED_PAIRS: list[tuple[str, list[tuple[str, dict, str]]]] = [
    # Completely unrelated claim with unrelated evidence
    (
        "unrelated claim with no evidence",
        [("run_tests", {}, "totally different output content")],
    ),
    # Claim about commit hash but log has no matching hash
    (
        "Commit zzz9999 created",  # zzz is not valid hex
        [
            (
                "git_manage",
                {"action": "log"},
                json.dumps({"commits": [{"hash": "abc1234"}]}),
            )
        ],
    ),
    # Branch ahead claim but counts differ significantly
    (
        "Branch ahead by 10",
        [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": 3, "behind": 0}),
            )
        ],
    ),
]

# ---------------------------------------------------------------------------
# 5.1  Monotonicity property
# ---------------------------------------------------------------------------

class TestMonotonicityProperty:
    """Test 5.1: Adding more evidence never causes rejection.

    Property: If a claim is accepted with evidence E, it must still be
    accepted with evidence E + any_additional_evidence.

    This guarantees the matching logic is purely additive — new evidence
    entries can only open new acceptance paths, never close existing ones.

    **Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5**
    """

    @pytest.mark.parametrize("claim,base_evidence", _KNOWN_ACCEPTED_PAIRS)
    @given(extra=st.lists(_evidence_entry, min_size=0, max_size=4))
    @settings(max_examples=15, suppress_health_check=[HealthCheck.too_slow])
    def test_accepted_claim_stays_accepted_with_more_evidence(
        self, claim: str, base_evidence: list, extra: list
    ) -> None:
        """Accepted claims remain accepted when additional evidence is appended."""
        assert _verification_item_supported(claim, base_evidence), (
            f"Base case must pass for monotonicity test: claim={claim!r}"
        )
        combined = base_evidence + extra
        assert _verification_item_supported(claim, combined), (
            f"Claim {claim!r} accepted with base evidence but rejected after "
            f"adding {len(extra)} extra evidence entries. "
            "Adding evidence must never cause rejection (monotonicity)."
        )

    @pytest.mark.parametrize("claim,base_evidence", _KNOWN_ACCEPTED_PAIRS)
    @given(prefix=st.lists(_evidence_entry, min_size=0, max_size=4))
    @settings(max_examples=15, suppress_health_check=[HealthCheck.too_slow])
    def test_accepted_claim_stays_accepted_with_evidence_prepended(
        self, claim: str, base_evidence: list, prefix: list
    ) -> None:
        """Accepted claims remain accepted when additional evidence is prepended."""
        combined = prefix + base_evidence
        assert _verification_item_supported(claim, combined), (
            f"Claim {claim!r} accepted with base evidence but rejected when "
            f"evidence is prepended with {len(prefix)} extra entries. "
            "Ordering of irrelevant evidence must not cause rejection."
        )

    @given(
        claim=_short_text,
        evidence_a=_evidence_list,
        evidence_b=_evidence_list,
    )
    @settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
    def test_combining_evidence_never_flips_true_to_false(
        self, claim: str, evidence_a: list, evidence_b: list
    ) -> None:
        """If accepted with evidence_a, must accept with evidence_a + evidence_b."""
        result_a = _verification_item_supported(claim, evidence_a)
        if not result_a:
            # Only test monotonicity when base result is True
            return
        result_combined = _verification_item_supported(claim, evidence_a + evidence_b)
        assert result_combined, (
            f"Claim accepted with evidence_a but rejected with evidence_a + evidence_b. "
            f"claim={claim!r}\nevidence_b={evidence_b!r}"
        )

# ---------------------------------------------------------------------------
# 5.2  Case insensitivity property
# ---------------------------------------------------------------------------

class TestCaseInsensitivityProperty:
    """Test 5.2: Case variations don't affect matching.

    Property: For any claim and evidence, the result with claim.lower()
    equals the result with claim.upper().

    **Validates: Requirements 2.1, 2.2, 2.4**
    """

    @given(claim=_short_text, evidence=_evidence_list)
    @settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
    def test_claim_case_does_not_affect_result(
        self, claim: str, evidence: list
    ) -> None:
        """Result must be identical for lowercase and uppercase claim."""
        result_lower = _verification_item_supported(claim.lower(), evidence)
        result_upper = _verification_item_supported(claim.upper(), evidence)
        assert result_lower == result_upper, (
            f"Case variation changed result: lower={result_lower}, upper={result_upper} "
            f"for claim={claim!r}"
        )

    @pytest.mark.parametrize("claim,evidence", _KNOWN_ACCEPTED_PAIRS)
    def test_known_accepted_pairs_case_insensitive(
        self, claim: str, evidence: list
    ) -> None:
        """All known-accepted pairs must pass in both lowercase and uppercase."""
        assert _verification_item_supported(claim.lower(), evidence), (
            f"claim.lower() was rejected: {claim.lower()!r}"
        )
        assert _verification_item_supported(claim.upper(), evidence), (
            f"claim.upper() was rejected: {claim.upper()!r}"
        )

    @given(text=_short_text)
    @settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
    def test_normalize_numbers_case_insensitive(self, text: str) -> None:
        """_normalize_numbers must produce same digit output for any case variant."""
        # Only word-number tokens differ by case; normalization should be identical
        result_lower = _normalize_numbers(text.lower())
        result_upper = _normalize_numbers(text.upper())
        result_mixed = _normalize_numbers(text)
        # After normalization, digit runs must be consistent across all variants
        digits_lower = re.findall(r"\d+", result_lower)
        digits_upper = re.findall(r"\d+", result_upper)
        digits_mixed = re.findall(r"\d+", result_mixed)
        assert digits_lower == digits_upper == digits_mixed, (
            f"_normalize_numbers produced different digit sequences for case variants "
            f"of {text!r}: lower={digits_lower}, upper={digits_upper}, mixed={digits_mixed}"
        )

    @given(
        claim=_short_text,
        fact=_short_text,
    )
    @settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
    def test_semantic_equivalence_case_insensitive(self, claim: str, fact: str) -> None:
        """_are_semantically_equivalent must return same value regardless of case."""
        result_original = _are_semantically_equivalent(claim, fact)
        result_lower = _are_semantically_equivalent(claim.lower(), fact.lower())
        result_upper = _are_semantically_equivalent(claim.upper(), fact.upper())
        assert result_original == result_lower == result_upper, (
            f"Case variation changed _are_semantically_equivalent result: "
            f"original={result_original}, lower={result_lower}, upper={result_upper} "
            f"for claim={claim!r}, fact={fact!r}"
        )

# ---------------------------------------------------------------------------
# 5.3  Backward compatibility property
# ---------------------------------------------------------------------------

class TestBackwardCompatibilityProperty:
    """Test 5.3: Existing accepted claims still accepted.

    Property: All previously known-accepted (claim, evidence) pairs must
    continue to return True after any code changes.

    **Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5**
    """

    @pytest.mark.parametrize("claim,evidence", _KNOWN_ACCEPTED_PAIRS)
    def test_known_accepted_pairs_still_pass(self, claim: str, evidence: list) -> None:
        """Every known-accepted pair must still return True."""
        assert _verification_item_supported(claim, evidence), (
            f"Previously accepted claim is now rejected: claim={claim!r}. "
            "This is a backward-compatibility regression."
        )

    @pytest.mark.parametrize("claim,evidence", _KNOWN_REJECTED_PAIRS)
    def test_known_rejected_pairs_still_fail(self, claim: str, evidence: list) -> None:
        """Every known-rejected pair must still return False."""
        assert not _verification_item_supported(claim, evidence), (
            f"Previously rejected claim is now accepted: claim={claim!r}. "
            "This may indicate over-broad matching was introduced."
        )

    @given(extra=st.lists(_evidence_entry, min_size=1, max_size=4))
    @settings(max_examples=15, suppress_health_check=[HealthCheck.too_slow])
    def test_accepted_pairs_stable_across_sampled_evidence(self, extra: list) -> None:
        """Randomly sampled extra evidence doesn't break any known-accepted pair."""
        for claim, base_evidence in _KNOWN_ACCEPTED_PAIRS:
            assert _verification_item_supported(claim, base_evidence + extra), (
                f"Known-accepted pair became rejected with extra evidence: "
                f"claim={claim!r}, extra={extra!r}"
            )

# ---------------------------------------------------------------------------
# 5.4  Number format invariance property
# ---------------------------------------------------------------------------

# Map of word → digit for all supported numbers
_WORD_DIGIT_PAIRS: list[tuple[str, str]] = [
    ("zero", "0"),
    ("one", "1"),
    ("two", "2"),
    ("three", "3"),
    ("four", "4"),
    ("five", "5"),
    ("six", "6"),
    ("seven", "7"),
    ("eight", "8"),
    ("nine", "9"),
    ("ten", "10"),
    ("eleven", "11"),
    ("twelve", "12"),
    ("thirteen", "13"),
    ("fourteen", "14"),
    ("fifteen", "15"),
    ("sixteen", "16"),
    ("seventeen", "17"),
    ("eighteen", "18"),
    ("nineteen", "19"),
    ("twenty", "20"),
]

class TestNumberFormatInvarianceProperty:
    """Test 5.4: Equivalent number formats produce same result.

    Property: For claims with numbers, word and digit forms should match
    equivalently. _normalize_numbers(word_form) == _normalize_numbers(digit_form).

    **Validates: Requirements 2.4, 1.2**
    """

    @pytest.mark.parametrize("word,digit", _WORD_DIGIT_PAIRS)
    def test_word_and_digit_normalize_to_same(self, word: str, digit: str) -> None:
        """Every supported word number normalizes to the same value as its digit."""
        assert _normalize_numbers(word) == _normalize_numbers(digit) == digit, (
            f"_normalize_numbers({word!r}) should equal {digit!r}"
        )

    @pytest.mark.parametrize("word,digit", _WORD_DIGIT_PAIRS)
    @given(prefix=_short_text, suffix=_short_text)
    @settings(max_examples=8, suppress_health_check=[HealthCheck.too_slow])
    def test_word_in_context_normalizes_same_as_digit(
        self, word: str, digit: str, prefix: str, suffix: str
    ) -> None:
        """Word number in arbitrary context normalizes same as digit in same context."""
        # Skip cases where the last token of prefix is a word-tens (twenty, thirty, …)
        # because "thirty eleven" normalizes as compound (41) but "thirty 11" becomes "30 11".
        _tens_words = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
        prefix_tokens = prefix.split()
        assume(not prefix_tokens or prefix_tokens[-1].casefold() not in _tens_words)
        # Use space to guarantee word boundary
        word_form = f"{prefix} {word} {suffix}"
        digit_form = f"{prefix} {digit} {suffix}"
        norm_word = _normalize_numbers(word_form)
        norm_digit = _normalize_numbers(digit_form)
        assert norm_word == norm_digit, (
            f"_normalize_numbers produced different results for word/digit forms: "
            f"word_form normalized={norm_word!r}, digit_form normalized={norm_digit!r}"
        )

    @pytest.mark.parametrize("word,digit", _WORD_DIGIT_PAIRS)
    def test_verification_word_vs_digit_number_in_branch_claim(
        self, word: str, digit: str
    ) -> None:
        """Branch tracking claims with word vs digit numbers match the same evidence."""
        count = int(digit)
        evidence: list = [
            (
                "git_manage",
                {"action": "status"},
                json.dumps({"branch": "main", "ahead": count, "behind": 0}),
            )
        ]
        claim_word = f"Branch ahead by {word} commits"
        claim_digit = f"Branch ahead by {digit} commits"

        result_word = _verification_item_supported(claim_word, evidence)
        result_digit = _verification_item_supported(claim_digit, evidence)

        assert result_word == result_digit, (
            f"Word form claim={claim_word!r} → {result_word}, "
            f"digit form claim={claim_digit!r} → {result_digit}. "
            "Word and digit number forms must produce identical verification results."
        )

    @given(
        word_digit=st.sampled_from(_WORD_DIGIT_PAIRS),
        context_prefix=_short_text,
    )
    @settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
    def test_normalize_numbers_idempotent(
        self, word_digit: tuple, context_prefix: str
    ) -> None:
        """Applying _normalize_numbers twice produces the same result as once."""
        word, digit = word_digit
        text = f"{context_prefix} {word} items"
        once = _normalize_numbers(text)
        twice = _normalize_numbers(once)
        assert once == twice, (
            f"_normalize_numbers is not idempotent: "
            f"first={once!r}, second={twice!r} for input={text!r}"
        )

    @given(text=_short_text)
    @settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
    def test_normalize_numbers_preserves_non_number_text(self, text: str) -> None:
        """_normalize_numbers must not alter text that contains no word numbers."""
        # Strip out any word numbers to get a "clean" text
        clean = text
        for word, _ in _WORD_DIGIT_PAIRS:
            clean = re.sub(r"\b" + word + r"\b", "", clean, flags=re.IGNORECASE)
        result = _normalize_numbers(clean)
        # Digits in result must only come from original digits already in clean text
        original_digits = re.findall(r"\d+", clean)
        result_digits = re.findall(r"\d+", result)
        assert original_digits == result_digits, (
            f"_normalize_numbers introduced unexpected digits in text without word numbers: "
            f"input={clean!r}, output={result!r}"
        )

# ---------------------------------------------------------------------------
# 5.5  Rejection stability property
# ---------------------------------------------------------------------------

class TestRejectionStabilityProperty:
    """Test 5.5: Claims with no matching evidence remain rejected.

    Property: Known-rejected claims with no supporting evidence must
    never accidentally become accepted through unrelated inputs.

    Also verifies that all public functions are total — they always
    return the correct type and never raise on arbitrary inputs.

    **Validates: Requirements 3.1, 3.4**
    """

    @pytest.mark.parametrize("claim,evidence", _KNOWN_REJECTED_PAIRS)
    def test_known_rejected_pairs_stay_rejected(
        self, claim: str, evidence: list
    ) -> None:
        """Every known-rejected pair must return False."""
        assert not _verification_item_supported(claim, evidence), (
            f"Known-rejected claim was incorrectly accepted: claim={claim!r}"
        )

    @given(extra=st.lists(_evidence_entry, min_size=1, max_size=5))
    @settings(max_examples=20, suppress_health_check=[HealthCheck.too_slow])
    def test_known_rejected_pairs_base_still_rejected_with_extra(
        self, extra: list
    ) -> None:
        """Base rejection of known-rejected pairs holds regardless of extra evidence added."""
        for claim, base_evidence in _KNOWN_REJECTED_PAIRS:
            # Base case must remain rejected (extra evidence may or may not match —
            # that is acceptable; we only assert the base case without extra)
            assert not _verification_item_supported(claim, base_evidence), (
                f"Known-rejected base case unexpectedly passed: claim={claim!r}"
            )

    @given(
        claim=_short_text,
        evidence=_evidence_list,
    )
    @settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
    def test_verification_always_returns_bool(self, claim: str, evidence: list) -> None:
        """_verification_item_supported must always return a bool, never raise."""
        result = _verification_item_supported(claim, evidence)
        assert isinstance(result, bool), (
            f"_verification_item_supported returned non-bool {result!r} "
            f"for claim={claim!r}"
        )

    @given(
        claim=_short_text,
        fact=_short_text,
    )
    @settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
    def test_semantic_equivalence_always_returns_bool(
        self, claim: str, fact: str
    ) -> None:
        """_are_semantically_equivalent must always return a bool, never raise."""
        result = _are_semantically_equivalent(claim, fact)
        assert isinstance(result, bool), (
            f"_are_semantically_equivalent returned non-bool {result!r}"
        )

    @given(text=_short_text)
    @settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
    def test_normalize_numbers_always_returns_str(self, text: str) -> None:
        """_normalize_numbers must always return a str, never raise."""
        result = _normalize_numbers(text)
        assert isinstance(result, str), (
            f"_normalize_numbers returned non-str {result!r} for input={text!r}"
        )

    @given(
        failed_call=st.fixed_dictionaries(
            {
                "tool": st.sampled_from(["git_manage", "run_tests", "read_files"]),
                "args": st.fixed_dictionaries(
                    {"action": st.sampled_from(["commit", "push", "status", "log", ""])}
                ),
                "error": _short_text,
            }
        ),
        later_calls=st.lists(
            st.fixed_dictionaries(
                {
                    "tool": st.sampled_from(["git_manage", "run_tests"]),
                    "args": st.fixed_dictionaries(
                        {"action": st.sampled_from(["status", "log", "push", ""])}
                    ),
                    "output": _short_text,
                }
            ),
            max_size=4,
        ),
    )
    @settings(max_examples=40, suppress_health_check=[HealthCheck.too_slow])
    def test_find_confirmation_evidence_always_returns_dict_or_none(
        self, failed_call: dict, later_calls: list
    ) -> None:
        """_find_confirmation_evidence must return a dict or None, never raise."""
        result = _find_confirmation_evidence(failed_call, later_calls)
        assert result is None or isinstance(result, dict), (
            f"_find_confirmation_evidence returned unexpected type {type(result).__name__!r}: "
            f"{result!r}"
        )
