// Command goinfer-kl scores a model against a llama.cpp KL-divergence base file (internal/app/klapp). This root build is
// pure Go and runs the CPU backend; the CUDA build is github.com/townsendmerino/goinfer/backend/cuda/cmd/kl.
//
//	go run ./cmd/kl -model MODEL.gguf -base BASE.bin [-quant int4]
package main

import "github.com/townsendmerino/goinfer/internal/app/klapp"

func main() { klapp.Main() }
