// Command goinfer-kl with the CUDA backend compiled in (internal/app/klapp):
//
//	CGO_ENABLED=0 go build -tags cuda github.com/townsendmerino/goinfer/backend/cuda/cmd/kl
//	GOINFER_CUDA_SPLIT=even ./kl -model MODEL.gguf -base BASE.bin -backend cuda -quant int4
package main

import (
	_ "github.com/townsendmerino/goinfer/backend/cuda"
	"github.com/townsendmerino/goinfer/internal/app/klapp"
)

func main() { klapp.Main() }
