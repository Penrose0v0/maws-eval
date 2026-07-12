"""Tests for maws_eval.geometry.pairs."""

from maws_eval.geometry.pairs import sample_inter_agent_pairs, sample_intra_agent_pairs


def test_sample_intra_agent_pairs_basic():
    pairs = sample_intra_agent_pairs("Alpha", timesteps=[0, 1, 2, 4, 8], temporal_offsets=[1, 2, 4])

    got = {(p.timestep_a, p.timestep_b) for p in pairs}
    # 0->1(off1), 0->2(off2), 0->4(off4), 1->2(off1), 2->4(off2), 4->8(off4)
    assert got == {(0, 1), (0, 2), (0, 4), (1, 2), (2, 4), (4, 8)}
    assert all(p.pair_type == "intra" for p in pairs)
    assert all(p.agent_a == "Alpha" and p.agent_b == "Alpha" for p in pairs)


def test_sample_intra_agent_pairs_skips_missing_targets():
    # Timestep 5 has no timestep 5+1=6 or 5+2=7 available.
    pairs = sample_intra_agent_pairs("Alpha", timesteps=[5, 10], temporal_offsets=[1, 2, 5])

    got = {(p.timestep_a, p.timestep_b) for p in pairs}
    assert got == {(5, 10)}  # only the offset=5 pair survives


def test_sample_inter_agent_pairs_uses_intersection():
    # Alpha has an extra trailing timestep (347) that Bravo lacks.
    timesteps_a = list(range(348))
    timesteps_b = list(range(347))

    pairs = sample_inter_agent_pairs("Alpha", timesteps_a, "Bravo", timesteps_b)

    assert len(pairs) == 347
    assert all(p.pair_type == "inter" for p in pairs)
    assert all(p.timestep_a == p.timestep_b for p in pairs)
    assert max(p.timestep_a for p in pairs) == 346


def test_sample_inter_agent_pairs_no_overlap():
    pairs = sample_inter_agent_pairs("Alpha", [0, 1, 2], "Bravo", [10, 11, 12])

    assert pairs == []
