from outage_vrptw.stats import block_bootstrap_pct, pooled_pct, wilcoxon_test


def test_pooled_pct_is_a_ratio_of_totals():
    assert pooled_pct([1, 3], [2, 2]) == 0.0
    assert pooled_pct([1], [0]) is None


def test_bootstrap_is_reproducible_and_brackets_the_estimate():
    x = [10, 12, 9, 14, 11, 13]
    y = [12, 15, 10, 15, 13, 16]
    blocks = ["a", "a", "b", "b", "c", "c"]
    lo, hi = block_bootstrap_pct(x, y, blocks, replicates=2000)
    assert (lo, hi) == tuple(block_bootstrap_pct(x, y, blocks, replicates=2000))
    assert lo <= pooled_pct(x, y) <= hi


def test_wilcoxon_drops_zero_differences():
    result = wilcoxon_test([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1])
    assert result["ties"] == 1 and result["n_nonzero"] == 5
