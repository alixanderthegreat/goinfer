- **A vision model serves several generations on a resident.** A model with a vision tower ran one generation at a time, even
  on a resident that serves several (a batching dense family, or `GOINFER_RESIDENT_INTERLEAVE=1` on two or more KV slots).
  Text turns now share it like any other model's, and a turn with an image or audio takes the model whole. It waits for the
  text turns running, and the turns after it wait for it, so it claims the resident and never finds it held. Admission stays
  first in, first out. A rerank or system-one call on such a model takes it whole too. On the CPU, a vision model still runs
  one generation at a time.
