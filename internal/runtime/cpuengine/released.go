package cpuengine

// released is the refusal of every layer walk once the model's host layer matrices were dropped (hostrelease.Release): the
// walkers would read matrices that are gone. The entry points into WalkToken, WalkBatch and WalkMulti check it.
func (m *Engine) released() error { return m.W.Released() }
