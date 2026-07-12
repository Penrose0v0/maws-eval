"""Pair sampling for RPE.

Samples intra-agent (same agent, different timestep) and inter-agent
(different agent, same timestep) frame pairs, independent of the final
dataset layout. See docs/RPE_SPEC.md for pair semantics.

On real SolarisEngine data (solaris-new2), the two agents' trajectories
commonly differ by ~1 frame at the tail (one bot's recording stops a
tick before/after the other's), so inter-agent same-timestep sampling
uses the intersection of both agents' available timesteps rather than
assuming equal frame counts.
"""

from dataclasses import dataclass
from typing import List, Sequence


@dataclass
class FramePair:
    """One sampled frame pair for RPE, per docs/RPE_SPEC.md."""

    agent_a: str
    timestep_a: int
    agent_b: str
    timestep_b: int
    pair_type: str  # "intra" or "inter"


def sample_intra_agent_pairs(
    agent: str,
    timesteps: Sequence[int],
    temporal_offsets: Sequence[int] = (1, 2, 4, 8),
) -> List[FramePair]:
    """Same-agent pairs at fixed temporal offsets.

    For each timestep t and offset o, pairs (t, t+o) only if t+o is
    itself an available timestep (timesteps need not be contiguous).
    """
    available = set(timesteps)
    pairs = []
    for t in timesteps:
        for offset in temporal_offsets:
            t2 = t + offset
            if t2 in available:
                pairs.append(FramePair(agent_a=agent, timestep_a=t, agent_b=agent, timestep_b=t2, pair_type="intra"))
    return pairs


def sample_inter_agent_pairs(
    agent_a: str,
    timesteps_a: Sequence[int],
    agent_b: str,
    timesteps_b: Sequence[int],
) -> List[FramePair]:
    """Same-timestep pairs across two different agents.

    Uses the intersection of both agents' available timesteps.
    """
    common_timesteps = sorted(set(timesteps_a) & set(timesteps_b))
    return [
        FramePair(agent_a=agent_a, timestep_a=t, agent_b=agent_b, timestep_b=t, pair_type="inter")
        for t in common_timesteps
    ]
