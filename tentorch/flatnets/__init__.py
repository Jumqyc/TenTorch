'''
The state and operator layers of the per-leg engine: the MPS, the MPO and their contractions.

The tensor layer is `tentorch.tensors.flat`; a site tensor carries its legs as a flat list with a
sign each, one dense block per assignment of a sector to every leg, and no fusion tree.
'''
