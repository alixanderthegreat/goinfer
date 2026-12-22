- **Two generations at once keep their prefix snapshots.** On a resident serving several generations (a batching family, or
  `GOINFER_RESIDENT_INTERLEAVE`), a prompt's prefill planned none of the snapshot marks the one-at-a-time path takes. Those
  marks are where the next turn parts from this prompt (`KVScope.Keep`) and the message boundaries. A recurrent model then
  took no snapshot at all, and every next turn prefilled its whole history. The concurrent prefill now takes the same marks:
  a chunk ends at a mark and calls it in its own section, and the marks no chunk reached split the last section.
