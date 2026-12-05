"""The raw bar store (data pipeline v2, stage P2): per-coin base bars as downloaded, written once, read by memmap.

PURPOSE:  Package of the raw store: sources (where a coin's bars come from), QC checks (per-bar masks), the frame
          converter, the streaming build with its reporter, and the reader.
          Spec: docs/plans/2026-12-05-p2-store-spec.md.
TAGS:     raw store, bar store, base frame, 15m, sources, qc, frame converter, streaming build, memmap, P2
PITFALLS: the store never converts or normalises the base bars; a larger frame is made by the frame converter when
          read. Bad bars stay in the store and are only MARKED by QC masks (the index skips them later, P4).
"""
