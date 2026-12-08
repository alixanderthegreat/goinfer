- **A Qwen4-MoE conversation that returns after others used its slot answers again, and a prefill that cannot continue from reused
  rows starts over.** A prefix snapshot of a Qwen4-MoE model on CUDA (one device or a layer split) now holds the model's own
  per-sequence state beside the KV rows: the token history the n-gram block hashes, the indexer's compressed keys and tail, and the
  n-gram conv rings. Before, a restore after another conversation failed every turn with no tokens (a 200 whose stream carried only
  an error), and a restore into the conversation's own slot continued from stale n-gram rings. On any model, a prefill that
  continues from reused rows and fails is now run again from position 0, and the snapshots it could have restored are dropped.
