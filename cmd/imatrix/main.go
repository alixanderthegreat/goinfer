// Command imatrix reads importance matrices in llama.cpp's GGUF imatrix format (internal/runtime/imatrix).
//
//	imatrix stat FILE              one line per weight: rows, mean and peak input energy per column, and the share of
//	                               the energy in the busiest 1% of columns; sorted by name, -sort mean|top1 to rank
//	imatrix export [-bins N] FILE  the same summaries plus each weight's per-column profile pooled into N bins, as JSON
//	imatrix diff A B               per shared weight: the cosine similarity of the two profiles and B's energy over A's
//	imatrix copy IN OUT            read IN and write it back out, unchanged in meaning (a check of the writer)
//
// It exits 2 on a usage error or an unreadable file.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"

	"github.com/townsendmerino/goinfer/internal/runtime/imatrix"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	cmd, args := os.Args[1], os.Args[2:]
	var err error
	switch cmd {
	case "stat":
		err = stat(os.Stdout, args)
	case "export":
		err = export(os.Stdout, args)
	case "diff":
		err = diff(os.Stdout, args)
	case "copy":
		err = cp(args)
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "imatrix:", err)
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: imatrix stat [-sort name|mean|top1] FILE | export [-bins N] FILE | diff A B | copy IN OUT")
	os.Exit(2)
}

func read(fs *flag.FlagSet, args []string, n int) ([]*imatrix.File, error) {
	if err := fs.Parse(args); err != nil {
		return nil, err
	}
	if fs.NArg() != n {
		usage()
	}
	var out []*imatrix.File
	for _, p := range fs.Args() {
		f, err := imatrix.ReadFile(p)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		out = append(out, f)
	}
	return out, nil
}

func stat(w io.Writer, args []string) error {
	fs := flag.NewFlagSet("stat", flag.ContinueOnError)
	by := fs.String("sort", "name", "order: name, mean (busiest first) or top1 (most concentrated first)")
	files, err := read(fs, args, 1)
	if err != nil {
		return err
	}
	f := files[0]
	var ss []imatrix.Summary
	for _, e := range f.Entries {
		ss = append(ss, e.Summarize())
	}
	switch *by {
	case "mean":
		sort.SliceStable(ss, func(i, j int) bool { return ss[i].Mean > ss[j].Mean })
	case "top1":
		sort.SliceStable(ss, func(i, j int) bool { return ss[i].Top1 > ss[j].Top1 })
	case "name":
	default:
		return fmt.Errorf("unknown -sort %q", *by)
	}
	fmt.Fprintf(w, "# %d weights, %d chunks of %d tokens, datasets %v\n", len(f.Entries), f.ChunkCount, f.ChunkSize, f.Datasets)
	fmt.Fprintf(w, "%-44s %8s %10s %12s %12s %6s\n", "weight", "columns", "rows", "mean x²", "peak x²", "top1%")
	for _, s := range ss {
		fmt.Fprintf(w, "%-44s %8d %10.0f %12.4g %12.4g %6.1f\n", s.Name, s.NPerRow, s.Rows, s.Mean, s.Max, 100*s.Top1)
	}
	return nil
}

// exported is export's JSON: the file's metadata and one record per weight.
type exported struct {
	Datasets    []string     `json:"datasets"`
	ChunkCount  uint32       `json:"chunk_count"`
	ChunkSize   uint32       `json:"chunk_size"`
	NextNLayers uint32       `json:"n_layer_nextn,omitempty"`
	Weights     []exportedWt `json:"weights"`
}

type exportedWt struct {
	Name    string    `json:"name"`
	Columns int       `json:"columns"`
	Rows    float64   `json:"rows"`
	Mean    float64   `json:"mean"`
	Max     float64   `json:"max"`
	Top1    float64   `json:"top1"`
	Bins    []float64 `json:"bins"`
}

func export(w io.Writer, args []string) error {
	fs := flag.NewFlagSet("export", flag.ContinueOnError)
	bins := fs.Int("bins", 64, "bins per profile")
	files, err := read(fs, args, 1)
	if err != nil {
		return err
	}
	f := files[0]
	out := exported{Datasets: f.Datasets, ChunkCount: f.ChunkCount, ChunkSize: f.ChunkSize, NextNLayers: f.NextNLayers}
	for _, e := range f.Entries {
		s := e.Summarize()
		b := imatrix.Bins(e.Profile(), *bins)
		for i, v := range b {
			b[i] = round4(v)
		}
		out.Weights = append(out.Weights, exportedWt{s.Name, s.NPerRow, s.Rows, round4(s.Mean), round4(s.Max), round4(s.Top1), b})
	}
	enc := json.NewEncoder(w)
	return enc.Encode(out)
}

// round4 keeps four significant digits, enough for a plot, so an export of a large model stays small.
func round4(v float64) float64 {
	if v == 0 || math.IsInf(v, 0) || math.IsNaN(v) {
		return 0
	}
	p := math.Pow(10, 3-math.Floor(math.Log10(math.Abs(v))))
	return math.Round(v*p) / p
}

func diff(w io.Writer, args []string) error {
	fs := flag.NewFlagSet("diff", flag.ContinueOnError)
	files, err := read(fs, args, 2)
	if err != nil {
		return err
	}
	cs := imatrix.Compare(files[0], files[1])
	sort.SliceStable(cs, func(i, j int) bool { return cs[i].Cosine < cs[j].Cosine })
	fmt.Fprintf(w, "# %d shared weights, least alike first\n%-44s %8s %8s\n", len(cs), "weight", "cosine", "B/A")
	for _, c := range cs {
		fmt.Fprintf(w, "%-44s %8.4f %8.3f\n", c.Name, c.Cosine, c.Ratio)
	}
	return nil
}

func cp(args []string) error {
	if len(args) != 2 {
		usage()
	}
	f, err := imatrix.ReadFile(args[0])
	if err != nil {
		return fmt.Errorf("%s: %w", args[0], err)
	}
	return imatrix.WriteFile(args[1], f)
}
