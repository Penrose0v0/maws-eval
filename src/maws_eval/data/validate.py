"""Dataset validation utilities.

Checks that loaded Episode/AgentTrajectory/GeneratedSequence data is
well-formed (shapes, required fields, agent/timestep alignment) before
metrics are computed.

TODO: implement once data/loader.py has a concrete loading path to
validate against.
"""
