- **A long prompt beside other generations prefills whole until someone waits.** Under `GOINFER_RESIDENT_INTERLEAVE`, on a
  resident whose prefill can stop between passes (a recurrent model; on a layer split, one whose prefill pipelines the ranges),
  a long prompt no longer prefills in `-prefill-chunk` pieces. It runs as one prefill to its next snapshot mark, so a split
  keeps its devices working at once. When another generation wants the resident, it stops at the next pass boundary, the
  waiter goes, and the prefill resumes where it stopped. Alone, it is as fast as a whole prefill; a newcomer waits one pass.
