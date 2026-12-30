// Docker Image Optimizer (dio)
//
// A single-file, zero-dependency CLI that analyzes a Dockerfile for the
// patterns that bloat container images and waste layers, scores it, and
// rewrites it into a leaner version: merged RUN layers, package-manager
// caches removed in the same layer that created them, dependency manifests
// copied before application source so build cache survives code changes,
// and (optionally) slimmer base images.
//
// Everything lives in this one file on purpose: no go.mod, no third-party
// packages, nothing to install. If you have Go, you can run it.
//
// Run it without building:
//
//	go run main.go demo
//	go run main.go analyze Dockerfile
//	go run main.go optimize Dockerfile -o Dockerfile.optimized
//	go run main.go optimize --aggressive Dockerfile
//	go run main.go image myapp:latest        (needs the docker CLI)
//	go run main.go selftest
//
// Build a single binary:
//
//	go build -o dio main.go                  (Linux / macOS)
//	go build -o dio.exe main.go              (Windows)
//
// Cross-compile for another platform from any machine:
//
//	GOOS=linux   GOARCH=amd64 go build -o dio-linux   main.go
//	GOOS=darwin  GOARCH=arm64 go build -o dio-mac     main.go
//	GOOS=windows GOARCH=amd64 go build -o dio.exe     main.go
//
// Exit codes: 0 = ok, 1 = error or a --fail-on threshold was hit,
// 2 = bad usage. That makes `analyze --fail-on high` usable as a CI gate.
//
// License: MIT. Use it, fork it, ship it.
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

const version = "1.0.0"

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

type nodeKind int

const (
	kindInstruction nodeKind = iota
	kindComment
	kindBlank
)

// node is one logical line of a Dockerfile: an instruction (with any line
// continuations already joined), a comment, or a blank line. Keeping
// comments and blanks as nodes lets the optimizer preserve the author's
// structure instead of regenerating the file from scratch.
type node struct {
	kind    nodeKind
	keyword string // upper-case instruction name, e.g. RUN (instructions only)
	args    string // everything after the keyword, continuations joined
	raw     string // original text (used verbatim for heredocs)
	line    int    // 1-based line where the node starts
	stage   int    // build stage index, -1 before the first FROM
	heredoc bool   // RUN/COPY with a <<EOF body: never rewritten
}

type stage struct {
	index int
	name  string // alias after AS, may be empty
	base  string // base image reference
	line  int
}

type dockerfile struct {
	nodes  []*node
	stages []stage
}

type finding struct {
	Rule     string `json:"rule"`
	Severity string `json:"severity"` // high | medium | low
	Line     int    `json:"line"`
	Title    string `json:"title"`
	Detail   string `json:"detail"`
	Fix      string `json:"fix"`
	SavingMB int    `json:"estimated_saving_mb,omitempty"`
}

type report struct {
	File             string    `json:"file"`
	Stages           int       `json:"stages"`
	Instructions     int       `json:"instructions"`
	FinalStageLayers int       `json:"final_stage_layers"`
	AllLayerSteps    int       `json:"all_layer_steps"`
	Score            int       `json:"score"`
	Grade            string    `json:"grade"`
	EstimatedSaving  string    `json:"estimated_saving"`
	Findings         []finding `json:"findings"`
}

type change struct {
	Line   int
	Detail string
}

var useColor bool

func main() {
	args := os.Args[1:]

	// --no-color may appear anywhere; pull it out before dispatch.
	filtered := args[:0]
	for _, a := range args {
		if a == "--no-color" {
			continue
		}
		filtered = append(filtered, a)
	}
	args = filtered
	useColor = isTTY() && os.Getenv("NO_COLOR") == "" && !hasFlag(args, "--no-color")

	if len(args) == 0 {
		if fileExists("Dockerfile") {
			os.Exit(runAnalyze([]string{"Dockerfile"}))
		}
		usage()
		fmt.Println("\nNo Dockerfile in this folder. Try:  go run main.go demo")
		return
	}

	switch args[0] {
	case "analyze", "check", "lint":
		os.Exit(runAnalyze(args[1:]))
	case "optimize", "opt":
		os.Exit(runOptimize(args[1:]))
	case "demo":
		os.Exit(runDemo())
	case "image":
		os.Exit(runImage(args[1:]))
	case "selftest", "test":
		os.Exit(runSelfTest())
	case "version", "-v", "--version":
		fmt.Println("docker-image-optimizer", version)
	case "help", "-h", "--help":
		usage()
	default:
		// `dio path/to/Dockerfile` is shorthand for analyze.
		if fileExists(args[0]) || args[0] == "-" {
			os.Exit(runAnalyze(args))
		}
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", args[0])
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Print(`Docker Image Optimizer ` + version + ` - smaller images, fewer wasted layers

Usage:
  dio analyze  [Dockerfile] [--json] [--fail-on high|medium|low]
  dio optimize [Dockerfile] [-o Dockerfile.optimized] [--aggressive]
  dio image    <image:tag>          inspect a built image (needs docker CLI)
  dio demo                          see it work on a bloated sample
  dio selftest                      run the built-in test suite
  dio version

Notes:
  - With no file argument, ./Dockerfile is used. Use "-" to read stdin.
  - optimize prints the rewritten Dockerfile to stdout and the list of
    changes to stderr, so you can pipe it:  dio optimize > Dockerfile.new
  - --aggressive also swaps known base images for slim/alpine variants.
    Review those: alpine can break native dependencies.
  - analyze --fail-on high exits 1 when a high-severity issue exists (CI gate).
`)
}

// ---------------------------------------------------------------------------
// Small CLI helpers (hand-rolled so flags may come before or after the file)
// ---------------------------------------------------------------------------

type cliArgs struct {
	positional []string
	flags      map[string]bool
	values     map[string]string
}

func parseArgs(args []string, boolFlags, valueFlags []string) (cliArgs, error) {
	out := cliArgs{flags: map[string]bool{}, values: map[string]string{}}
	isBool := func(s string) bool { return contains(boolFlags, s) }
	isValue := func(s string) bool { return contains(valueFlags, s) }

	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-" || !strings.HasPrefix(a, "-") {
			out.positional = append(out.positional, a)
			continue
		}
		name, val, hasVal := strings.TrimLeft(a, "-"), "", false
		if eq := strings.Index(name, "="); eq >= 0 {
			name, val, hasVal = name[:eq], name[eq+1:], true
		}
		switch {
		case isBool(name):
			out.flags[name] = true
		case isValue(name):
			if !hasVal {
				if i+1 >= len(args) {
					return out, fmt.Errorf("flag --%s needs a value", name)
				}
				i++
				val = args[i]
			}
			out.values[name] = val
		default:
			return out, fmt.Errorf("unknown flag %q", a)
		}
	}
	return out, nil
}

func readInput(path string) (string, string, error) {
	if path == "" {
		path = "Dockerfile"
	}
	if path == "-" {
		b, err := io.ReadAll(os.Stdin)
		return string(b), "<stdin>", err
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return "", path, err
	}
	return string(b), path, nil
}

func isTTY() bool {
	fi, err := os.Stdout.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

func hasFlag(args []string, flag string) bool { return contains(args, flag) }

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func fileExists(path string) bool {
	fi, err := os.Stat(path)
	return err == nil && !fi.IsDir()
}

func paint(code, s string) string {
	if !useColor {
		return s
	}
	return "\x1b[" + code + "m" + s + "\x1b[0m"
}

func bold(s string) string { return paint("1", s) }

func severityPaint(sev, s string) string {
	switch sev {
	case "high":
		return paint("31;1", s)
	case "medium":
		return paint("33;1", s)
	default:
		return paint("36", s)
	}
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

func runAnalyze(args []string) int {
	parsed, err := parseArgs(args, []string{"json"}, []string{"fail-on"})
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		return 2
	}
	path := ""
	if len(parsed.positional) > 0 {
		path = parsed.positional[0]
	}
	src, name, err := readInput(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, "error: cannot read Dockerfile:", err)
		return 1
	}

	rep := analyze(parseDockerfile(src), name, name != "<stdin>")

	if parsed.flags["json"] {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			return 1
		}
	} else {
		printReport(rep)
	}

	if threshold := parsed.values["fail-on"]; threshold != "" {
		for _, f := range rep.Findings {
			if severityRank(f.Severity) <= severityRank(threshold) {
				if !parsed.flags["json"] {
					fmt.Printf("\nFailing: found %s-severity issue(s), threshold is %s.\n", f.Severity, threshold)
				}
				return 1
			}
		}
	}
	return 0
}

func runOptimize(args []string) int {
	parsed, err := parseArgs(args, []string{"aggressive"}, []string{"o", "output"})
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		return 2
	}
	path := ""
	if len(parsed.positional) > 0 {
		path = parsed.positional[0]
	}
	src, name, err := readInput(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, "error: cannot read Dockerfile:", err)
		return 1
	}

	df := parseDockerfile(src)
	before := analyze(df, name, name != "<stdin>")
	optimized, changes := optimize(df, parsed.flags["aggressive"])
	after := analyze(parseDockerfile(optimized), name, name != "<stdin>")

	outPath := parsed.values["o"]
	if outPath == "" {
		outPath = parsed.values["output"]
	}

	summary := &strings.Builder{}
	fmt.Fprintf(summary, "%s: %d change(s), score %d (%s) -> %d (%s), final-stage layers %d -> %d\n",
		name, len(changes), before.Score, before.Grade, after.Score, after.Grade,
		before.FinalStageLayers, after.FinalStageLayers)
	for _, c := range changes {
		if c.Line > 0 {
			fmt.Fprintf(summary, "  line %-4d %s\n", c.Line, c.Detail)
		} else {
			fmt.Fprintf(summary, "  %s\n", c.Detail)
		}
	}
	if len(changes) == 0 {
		summary.WriteString("  Nothing to change. This Dockerfile is already lean.\n")
	}

	if outPath == "" {
		fmt.Fprint(os.Stderr, summary.String())
		fmt.Print(optimized)
		return 0
	}
	if err := os.WriteFile(outPath, []byte(optimized), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, "error: cannot write output:", err)
		return 1
	}
	fmt.Print(summary.String())
	fmt.Printf("Wrote %s (original untouched). Review it, then build:\n  docker build -f %s -t myapp:optimized .\n", outPath, outPath)
	return 0
}

const demoDockerfile = `FROM python:3.12
WORKDIR /app
COPY . .
RUN apt-get update
RUN apt-get install -y gcc curl
RUN pip install -r requirements.txt
RUN pip install gunicorn
ENV APP_SECRET=change-me
EXPOSE 8000
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:8000"]
`

func runDemo() int {
	fmt.Println(bold("Demo: a typical bloated Python Dockerfile"))
	fmt.Println(strings.Repeat("-", 60))
	fmt.Print(demoDockerfile)
	fmt.Println(strings.Repeat("-", 60))

	df := parseDockerfile(demoDockerfile)
	printReport(analyze(df, "Dockerfile (demo)", false))

	optimized, changes := optimize(df, true)
	fmt.Println()
	fmt.Println(bold("Optimized (--aggressive):"))
	fmt.Println(strings.Repeat("-", 60))
	fmt.Print(optimized)
	fmt.Println(strings.Repeat("-", 60))
	for _, c := range changes {
		fmt.Printf("  - %s\n", c.Detail)
	}
	fmt.Println("\nTry it on yours:  go run main.go analyze Dockerfile")
	return 0
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

var heredocRe = regexp.MustCompile(`<<[-]?['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?`)

func parseDockerfile(src string) *dockerfile {
	src = strings.ReplaceAll(src, "\r\n", "\n")
	lines := strings.Split(src, "\n")
	df := &dockerfile{}
	stageIdx := -1

	for i := 0; i < len(lines); i++ {
		rawLine := lines[i]
		trimmed := strings.TrimSpace(rawLine)
		startLine := i + 1

		switch {
		case trimmed == "":
			df.nodes = append(df.nodes, &node{kind: kindBlank, line: startLine, stage: stageIdx})
			continue
		case strings.HasPrefix(trimmed, "#"):
			df.nodes = append(df.nodes, &node{kind: kindComment, raw: trimmed, line: startLine, stage: stageIdx})
			continue
		}

		// Join backslash continuations into one logical line.
		logical := trimmed
		for strings.HasSuffix(logical, "\\") && i+1 < len(lines) {
			logical = strings.TrimSpace(strings.TrimSuffix(logical, "\\"))
			i++
			logical += " " + strings.TrimSpace(lines[i])
		}

		keyword, args := splitKeyword(logical)
		n := &node{kind: kindInstruction, keyword: keyword, args: args, raw: logical, line: startLine, stage: stageIdx}

		// Heredoc body (RUN <<EOF ... EOF): swallow it whole, never rewrite.
		if m := heredocRe.FindStringSubmatch(args); m != nil {
			n.heredoc = true
			body := []string{logical}
			for i+1 < len(lines) {
				i++
				body = append(body, lines[i])
				if strings.TrimSpace(lines[i]) == m[1] {
					break
				}
			}
			n.raw = strings.Join(body, "\n")
		}

		if keyword == "FROM" {
			stageIdx++
			n.stage = stageIdx
			base, alias := parseFrom(args)
			df.stages = append(df.stages, stage{index: stageIdx, name: alias, base: base, line: startLine})
		}
		df.nodes = append(df.nodes, n)
	}

	// Drop trailing blank nodes; the formatter adds one final newline.
	for len(df.nodes) > 0 && df.nodes[len(df.nodes)-1].kind == kindBlank {
		df.nodes = df.nodes[:len(df.nodes)-1]
	}
	return df
}

func splitKeyword(logical string) (string, string) {
	fields := strings.Fields(logical)
	if len(fields) == 0 {
		return "", ""
	}
	keyword := strings.ToUpper(fields[0])
	args := strings.TrimSpace(strings.TrimPrefix(logical, fields[0]))
	return keyword, args
}

// parseFrom extracts the base image and optional stage alias from FROM args,
// skipping flags such as --platform=linux/amd64.
func parseFrom(args string) (base, alias string) {
	fields := strings.Fields(args)
	for i, f := range fields {
		if strings.HasPrefix(f, "--") {
			continue
		}
		if base == "" {
			base = f
			continue
		}
		if strings.EqualFold(f, "as") && i+1 < len(fields) {
			alias = fields[i+1]
		}
	}
	return base, alias
}

// splitImageRef splits "registry:5000/team/python:3.12" into repo "python"
// and tag "3.12". The registry port colon must not be mistaken for a tag.
func splitImageRef(ref string) (repo, tag string) {
	ref = strings.Split(ref, "@")[0] // drop digest
	lastSlash := strings.LastIndex(ref, "/")
	name := ref[lastSlash+1:]
	if colon := strings.Index(name, ":"); colon >= 0 {
		return name[:colon], name[colon+1:]
	}
	return name, ""
}

// copyParts returns sources, destination and flags for COPY/ADD, handling
// both shell form (COPY a b /dest) and JSON form (COPY ["a", "/dest"]).
func copyParts(args string) (srcs []string, dest string, flags map[string]string) {
	flags = map[string]string{}
	rest := strings.TrimSpace(args)
	for strings.HasPrefix(rest, "--") {
		field := strings.Fields(rest)[0]
		if eq := strings.Index(field, "="); eq >= 0 {
			flags[field[2:eq]] = field[eq+1:]
		} else {
			flags[field[2:]] = "true"
		}
		rest = strings.TrimSpace(strings.TrimPrefix(rest, field))
	}
	if strings.HasPrefix(rest, "[") {
		var arr []string
		if err := json.Unmarshal([]byte(rest), &arr); err == nil && len(arr) >= 2 {
			return arr[:len(arr)-1], arr[len(arr)-1], flags
		}
	}
	fields := strings.Fields(rest)
	if len(fields) < 2 {
		return fields, "", flags
	}
	return fields[:len(fields)-1], fields[len(fields)-1], flags
}

func (df *dockerfile) instructions() []*node {
	var out []*node
	for _, n := range df.nodes {
		if n.kind == kindInstruction {
			out = append(out, n)
		}
	}
	return out
}

func createsLayer(keyword string) bool {
	return keyword == "RUN" || keyword == "COPY" || keyword == "ADD"
}

// ---------------------------------------------------------------------------
// Analyzer: the rule set
// ---------------------------------------------------------------------------

func severityRank(sev string) int {
	switch sev {
	case "high":
		return 0
	case "medium":
		return 1
	default:
		return 2
	}
}

var (
	pipInstallRe  = regexp.MustCompile(`(^|[\s;&|])(pip3?|python3?\s+-m\s+pip)\s+install(\s|$)`)
	aptInstallRe  = regexp.MustCompile(`(^|[\s;&|])apt(-get)?\s+([^;&|]*\s)?install(\s|$)`)
	apkAddRe      = regexp.MustCompile(`(^|[\s;&|])apk\s+add(\s|$)`)
	npmInstallRe  = regexp.MustCompile(`(^|[\s;&|])npm\s+(install|ci|i)(\s|$)`)
	yarnInstallRe = regexp.MustCompile(`(^|[\s;&|])yarn(\s+install)?(\s|$)`)
	secretNameRe  = regexp.MustCompile(`(?i)(password|passwd|secret|token|api[_-]?key|private[_-]?key|access[_-]?key)`)
	buildToolsRe  = regexp.MustCompile(`\b(gcc|g\+\+|make|build-essential|cmake|musl-dev|python3-dev|libpq-dev)\b|go\s+build|npm\s+run\s+build|cargo\s+build|mvn\s+package|gradle\s+build`)
)

func analyze(df *dockerfile, file string, checkDockerignore bool) report {
	var findings []finding
	add := func(rule, sev string, line int, title, detail, fix string, savingMB int) {
		findings = append(findings, finding{Rule: rule, Severity: sev, Line: line, Title: title, Detail: detail, Fix: fix, SavingMB: savingMB})
	}

	inst := df.instructions()
	finalStage := len(df.stages) - 1

	// --- Base images -------------------------------------------------------
	for _, st := range df.stages {
		if st.base == "" || st.base == "scratch" || strings.Contains(st.base, "$") {
			continue
		}
		repo, tag := splitImageRef(st.base)
		if tag == "" || tag == "latest" {
			add("unpinned-base", "high", st.line, "Base image is not pinned to a version",
				fmt.Sprintf("%q resolves to whatever is newest on build day, so builds are not reproducible and can grow without warning.", st.base),
				"Pin an exact tag, e.g. python:3.12-slim instead of python or python:latest.", 0)
		}
		if suggestion, saving, ok := slimSuggestion(repo, tag); ok {
			add("large-base", "medium", st.line, "Large base image",
				fmt.Sprintf("%q ships a full OS userland your app probably does not need.", st.base),
				"Try "+suggestion+" and test; slim/alpine variants are typically hundreds of MB smaller.", saving)
		}
	}

	// --- Per-instruction rules ---------------------------------------------
	hasUser, hasWorkdir := false, false
	copyAllLine := 0
	usesCacheMount := false
	packageManagerRun := false

	for idx, n := range inst {
		lower := strings.ToLower(n.args)
		switch n.keyword {
		case "USER":
			if n.stage == finalStage {
				hasUser = true
				if n.args == "root" || n.args == "0" || strings.HasPrefix(n.args, "root:") {
					add("root-user", "medium", n.line, "Container runs as root",
						"USER root means a compromised process owns the container filesystem.",
						"Create an unprivileged user (RUN useradd -m app) and add USER app.", 0)
				}
			}
		case "WORKDIR":
			if n.stage == finalStage {
				hasWorkdir = true
			}
		case "MAINTAINER":
			add("deprecated-maintainer", "low", n.line, "MAINTAINER is deprecated",
				"Docker deprecated MAINTAINER in favour of labels.",
				`Use LABEL org.opencontainers.image.authors="you@example.com".`, 0)
		case "ENV", "ARG":
			if name, value, ok := strings.Cut(n.args, "="); ok && secretNameRe.MatchString(name) && strings.Trim(value, `"' `) != "" {
				add("secret-in-image", "high", n.line, "Possible secret baked into the image",
					fmt.Sprintf("%s is set in the Dockerfile; anyone who pulls the image can read it with docker history.", strings.TrimSpace(name)),
					"Pass secrets at runtime (env/secret manager) or use BuildKit secret mounts, never ENV/ARG defaults.", 0)
			}
		case "ADD", "COPY":
			srcs, _, flags := copyParts(n.args)
			_, fromStage := flags["from"]
			for _, src := range srcs {
				if n.keyword == "ADD" && !fromStage && !isRemoteOrArchive(src) {
					add("add-vs-copy", "medium", n.line, "ADD used for a local file",
						"ADD silently unpacks archives and can fetch URLs; for plain local files it only adds surprise.",
						"Use COPY instead; keep ADD only for tar extraction or remote URLs.", 0)
				}
				if src == "." || src == "./" || src == "*" {
					copyAllLine = n.line
					// Cache-busting: source copied before dependencies install.
					// Look through the whole run of RUN steps that follows
					// (apt-get update often sits between COPY and pip/npm).
					installsAfterCopy := false
					for k := idx + 1; k < len(inst) && inst[k].keyword == "RUN" && inst[k].stage == n.stage; k++ {
						if dependencyManifest(inst[k].args) != "" || pipInstallRe.MatchString(strings.ToLower(inst[k].args)) {
							installsAfterCopy = true
						}
					}
					if installsAfterCopy {
						add("cache-busting-copy", "high", n.line, "Whole source tree copied before dependencies install",
							"Every code change invalidates the dependency layer, so pip/npm/etc. re-downloads everything on each build.",
							"Copy only the dependency manifest first, install, then COPY . . (the optimizer does this for you).", 0)
					}
				}
				for _, junk := range []string{"node_modules", ".git", "__pycache__", ".env"} {
					if src == junk || strings.HasPrefix(src, junk+"/") {
						add("junk-copied", "high", n.line, "Build junk copied into the image",
							fmt.Sprintf("%q does not belong in a production image and can leak local state.", src),
							"Remove it from COPY and add it to .dockerignore.", 80)
					}
				}
			}
		case "RUN":
			if strings.Contains(lower, "--mount=type=cache") {
				usesCacheMount = true
			}
			if pipInstallRe.MatchString(lower) || npmInstallRe.MatchString(lower) || aptInstallRe.MatchString(lower) {
				packageManagerRun = true
			}
			analyzeRun(n, lower, add)
		}
	}

	// --- Whole-file rules ----------------------------------------------------
	// Consecutive RUN instructions: one wasted layer each.
	for i := 0; i < len(inst); {
		if inst[i].keyword != "RUN" {
			i++
			continue
		}
		j := i
		for j < len(inst) && inst[j].keyword == "RUN" && inst[j].stage == inst[i].stage {
			j++
		}
		if count := j - i; count >= 2 {
			add("consecutive-run", "medium", inst[i].line, fmt.Sprintf("%d consecutive RUN instructions", count),
				"Each RUN is its own layer; files deleted in a later layer still occupy space in the earlier one.",
				"Merge them with && so cleanup happens in the same layer that created the files.", 20)
		}
		i = j
	}

	if len(df.stages) == 1 {
		for _, n := range inst {
			if n.keyword == "RUN" && buildToolsRe.MatchString(strings.ToLower(n.args)) {
				add("single-stage-build", "high", n.line, "Build tools ship in the final image",
					"Compilers and build steps run in the only stage, so they (and their caches) are part of the shipped image.",
					"Use a multi-stage build: compile in a builder stage, COPY --from=builder only the artifact into a slim runtime stage.", 250)
				break
			}
		}
	}

	if finalStage >= 0 && !hasUser {
		line := df.stages[finalStage].line
		add("root-user", "medium", line, "No USER instruction: container runs as root",
			"Without USER, the process runs as root inside the container.",
			"Create an unprivileged user and add USER <name> in the final stage.", 0)
	}
	if finalStage >= 0 && !hasWorkdir {
		add("no-workdir", "low", df.stages[finalStage].line, "No WORKDIR in the final stage",
			"Relative paths then depend on the base image's default directory.",
			"Set WORKDIR /app (or your app directory) explicitly.", 0)
	}
	if packageManagerRun && !usesCacheMount {
		add("no-cache-mount", "low", 0, "No BuildKit cache mounts",
			"Package downloads repeat from scratch whenever a layer is invalidated.",
			"Consider RUN --mount=type=cache,target=/root/.cache/pip (or the npm/apt equivalent) for faster rebuilds.", 0)
	}

	if checkDockerignore && copyAllLine > 0 {
		checkIgnoreFile(file, copyAllLine, add)
	}

	// --- Score ---------------------------------------------------------------
	sort.SliceStable(findings, func(a, b int) bool {
		if severityRank(findings[a].Severity) != severityRank(findings[b].Severity) {
			return severityRank(findings[a].Severity) < severityRank(findings[b].Severity)
		}
		return findings[a].Line < findings[b].Line
	})

	score, saving := 100, 0
	for _, f := range findings {
		switch f.Severity {
		case "high":
			score -= 12
		case "medium":
			score -= 7
		default:
			score -= 3
		}
		saving += f.SavingMB
	}
	if score < 0 {
		score = 0
	}
	if findings == nil {
		findings = []finding{}
	}

	finalLayers, allLayers := 0, 0
	for _, n := range inst {
		if createsLayer(n.keyword) {
			allLayers++
			if n.stage == finalStage {
				finalLayers++
			}
		}
	}

	savingText := "none estimated"
	if saving > 0 {
		savingText = fmt.Sprintf("up to ~%d MB (rough heuristic, verify by building)", saving)
	}

	return report{
		File: file, Stages: len(df.stages), Instructions: len(inst),
		FinalStageLayers: finalLayers, AllLayerSteps: allLayers,
		Score: score, Grade: grade(score), EstimatedSaving: savingText,
		Findings: findings,
	}
}

func analyzeRun(n *node, lower string, add func(string, string, int, string, string, string, int)) {
	if strings.Contains(lower, "apt-get update") && !aptInstallRe.MatchString(lower) {
		add("apt-update-alone", "medium", n.line, "apt-get update in its own layer",
			"A cached update layer goes stale and later installs can fail or pull old package lists.",
			"Run apt-get update and apt-get install in the same RUN.", 0)
	}
	if aptInstallRe.MatchString(lower) {
		if !strings.Contains(lower, "--no-install-recommends") {
			add("apt-recommends", "medium", n.line, "apt installs recommended packages",
				"Recommends pull in documentation and extras most containers never use.",
				"Add --no-install-recommends to apt-get install.", 50)
		}
		if !strings.Contains(lower, "/var/lib/apt/lists") {
			add("apt-lists-kept", "medium", n.line, "apt package lists kept in the layer",
				"/var/lib/apt/lists is dead weight once packages are installed.",
				"End the same RUN with: rm -rf /var/lib/apt/lists/*", 30)
		}
	}
	if strings.Contains(lower, "apt-get upgrade") || strings.Contains(lower, "dist-upgrade") || strings.Contains(lower, "apt upgrade") {
		add("apt-upgrade", "medium", n.line, "apt upgrade bloats and destabilizes the image",
			"Upgrading the whole base at build time makes builds non-reproducible and larger.",
			"Pin a current base image tag instead of upgrading inside the build.", 60)
	}
	if apkAddRe.MatchString(lower) && !strings.Contains(lower, "--no-cache") {
		add("apk-cache", "medium", n.line, "apk cache kept in the layer",
			"apk add without --no-cache leaves the package index in the image.",
			"Use apk add --no-cache.", 15)
	}
	if pipInstallRe.MatchString(lower) && !strings.Contains(lower, "--no-cache-dir") {
		add("pip-cache", "medium", n.line, "pip download cache kept in the layer",
			"pip caches wheels under /root/.cache, duplicating every package inside the image.",
			"Use pip install --no-cache-dir.", 40)
	}
	if npmInstallRe.MatchString(lower) {
		if strings.Contains(lower, "npm install") || strings.Contains(lower, "npm i ") {
			add("npm-install-vs-ci", "low", n.line, "npm install instead of npm ci",
				"npm install can resolve different versions than your lockfile; npm ci installs exactly the lockfile and is faster in CI.",
				"Use npm ci when package-lock.json exists (add --omit=dev for production).", 0)
		}
		if !strings.Contains(lower, "npm cache clean") {
			add("npm-cache", "low", n.line, "npm cache kept in the layer",
				"The npm cache duplicates downloaded tarballs inside the image.",
				"Append npm cache clean --force in the same RUN, or build in a separate stage.", 50)
		}
	}
	if yarnInstallRe.MatchString(lower) && strings.Contains(lower, "yarn") && !strings.Contains(lower, "yarn cache clean") && strings.Contains(lower, "install") {
		add("yarn-cache", "low", n.line, "yarn cache kept in the layer",
			"The yarn cache duplicates downloaded packages inside the image.",
			"Append yarn cache clean in the same RUN.", 50)
	}
	if (strings.Contains(lower, "curl") || strings.Contains(lower, "wget")) &&
		(strings.Contains(lower, "| sh") || strings.Contains(lower, "| bash") || strings.Contains(lower, "|sh") || strings.Contains(lower, "|bash")) {
		add("pipe-to-shell", "high", n.line, "Remote script piped straight into a shell",
			"The build executes whatever the server returns that day, unverified.",
			"Download a pinned release, verify its checksum, then run it.", 0)
	}
	if strings.Contains(lower, "sudo ") {
		add("sudo-in-build", "low", n.line, "sudo inside a build step",
			"Build steps already run as root; sudo only adds a package and confusion.",
			"Drop sudo from RUN commands.", 0)
	}
	if strings.HasPrefix(lower, "cd ") && strings.Contains(lower, "&&") {
		add("cd-in-run", "low", n.line, "cd inside RUN instead of WORKDIR",
			"cd only affects that one layer and hides where later commands run.",
			"Use WORKDIR to set the directory once.", 0)
	}
	if strings.Contains(lower, "chmod 777") || strings.Contains(lower, "chmod -r 777") {
		add("chmod-777", "medium", n.line, "chmod 777 makes files world-writable",
			"Any process in the container can then modify your application files.",
			"Grant the narrowest permissions the app user actually needs.", 0)
	}
}

func checkIgnoreFile(dockerfilePath string, copyAllLine int, add func(string, string, int, string, string, string, int)) {
	ignorePath := filepath.Join(filepath.Dir(dockerfilePath), ".dockerignore")
	content, err := os.ReadFile(ignorePath)
	if err != nil {
		add("no-dockerignore", "medium", copyAllLine, "No .dockerignore next to the Dockerfile",
			"COPY . . sends the whole folder as build context, including .git, dependencies and local secrets, slowing builds and risking leaks.",
			"Add a .dockerignore with at least: .git, node_modules, __pycache__, .env, *.md, .DS_Store", 0)
		return
	}
	text := string(content)
	for _, entry := range []string{".git", ".env"} {
		if !strings.Contains(text, entry) {
			add("dockerignore-gap", "low", copyAllLine, ".dockerignore does not exclude "+entry,
				entry+" can end up in the build context and, with COPY . ., in the image.",
				"Add "+entry+" to .dockerignore.", 0)
		}
	}
}

// slimSuggestion returns a leaner variant for well-known fat base images.
func slimSuggestion(repo, tag string) (string, int, bool) {
	if strings.Contains(tag, "slim") || strings.Contains(tag, "alpine") ||
		strings.Contains(tag, "distroless") || strings.Contains(tag, "jre") {
		return "", 0, false
	}
	switch repo {
	case "python":
		return "python:" + tagOr(tag, "3.12") + "-slim", 500, true
	case "node":
		return "node:" + tagOr(tag, "20") + "-slim (or -alpine)", 600, true
	case "ruby":
		return "ruby:" + tagOr(tag, "3") + "-slim", 450, true
	case "golang", "go":
		return "a multi-stage build ending in scratch/distroless (builder: golang:" + tagOr(tag, "1.22") + "-alpine)", 500, true
	case "php":
		return "php:" + tagOr(tag, "8") + "-fpm-alpine", 300, true
	case "openjdk", "eclipse-temurin", "amazoncorretto":
		return "a JRE-only alpine variant of your JDK image", 300, true
	case "ubuntu", "centos", "fedora":
		return "debian:bookworm-slim or an alpine variant of your runtime", 60, true
	case "debian":
		return "debian:" + tagOr(tag, "bookworm") + "-slim", 40, true
	case "nginx":
		return "nginx:" + tagOr(tag, "stable") + "-alpine", 120, true
	}
	return "", 0, false
}

func tagOr(tag, fallback string) string {
	if tag == "" || tag == "latest" {
		return fallback
	}
	return tag
}

func grade(score int) string {
	switch {
	case score >= 90:
		return "A"
	case score >= 75:
		return "B"
	case score >= 60:
		return "C"
	case score >= 40:
		return "D"
	default:
		return "F"
	}
}

func isRemoteOrArchive(src string) bool {
	lower := strings.ToLower(src)
	if strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") || strings.HasPrefix(lower, "git@") {
		return true
	}
	for _, ext := range []string{".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2"} {
		if strings.HasSuffix(lower, ext) {
			return true
		}
	}
	return false
}

func printReport(rep report) {
	fmt.Printf("%s %s\n", bold("Dockerfile:"), rep.File)
	fmt.Printf("Stages: %d   Instructions: %d   Final-stage layers: %d   Layer steps (all stages): %d\n",
		rep.Stages, rep.Instructions, rep.FinalStageLayers, rep.AllLayerSteps)
	fmt.Printf("Score: %s   Estimated saving: %s\n",
		bold(fmt.Sprintf("%d/100 (%s)", rep.Score, rep.Grade)), rep.EstimatedSaving)

	if len(rep.Findings) == 0 {
		fmt.Println("\n" + paint("32;1", "No issues found. This Dockerfile is already lean."))
		return
	}
	fmt.Printf("\n%d finding(s):\n", len(rep.Findings))
	for _, f := range rep.Findings {
		where := "whole file"
		if f.Line > 0 {
			where = fmt.Sprintf("line %d", f.Line)
		}
		fmt.Printf("\n%s %s (%s)\n", severityPaint(f.Severity, "["+strings.ToUpper(f.Severity)+"]"), bold(f.Title), where)
		fmt.Printf("  %s\n", f.Detail)
		fmt.Printf("  Fix: %s\n", f.Fix)
	}
	if strings.ContainsAny(rep.File, " <>") {
		fmt.Println("\nRun the optimizer to apply the mechanical fixes:  dio optimize Dockerfile -o Dockerfile.optimized")
	} else {
		fmt.Println("\nRun the optimizer to apply the mechanical fixes:  dio optimize " + rep.File + " -o Dockerfile.optimized")
	}
}

// ---------------------------------------------------------------------------
// Optimizer: safe, mechanical rewrites only. Anything that could change
// behaviour (slimmer base images) needs --aggressive and is called out.
// ---------------------------------------------------------------------------

func optimize(df *dockerfile, aggressive bool) (string, []change) {
	// Work on copies so the caller's parse tree stays untouched.
	nodes := make([]*node, 0, len(df.nodes))
	for _, n := range df.nodes {
		cp := *n
		nodes = append(nodes, &cp)
	}
	var changes []change
	record := func(line int, format string, args ...any) {
		changes = append(changes, change{Line: line, Detail: fmt.Sprintf(format, args...)})
	}

	nodes = stripGeneratedHeader(nodes)

	// 1. ADD -> COPY for plain local files.
	for _, n := range nodes {
		if n.kind != kindInstruction || n.keyword != "ADD" || n.heredoc {
			continue
		}
		srcs, _, flags := copyParts(n.args)
		if _, fromStage := flags["from"]; fromStage {
			continue
		}
		local := true
		for _, s := range srcs {
			if isRemoteOrArchive(s) {
				local = false
			}
		}
		if local && len(srcs) > 0 {
			n.keyword = "COPY"
			record(n.line, "ADD -> COPY (local files do not need ADD's archive/URL magic)")
		}
	}

	// 2. Dependency-manifest-first reordering for build cache. This runs
	// before RUN merging so a build step after the install (npm run build)
	// stays after the source copy where it belongs.
	nodes = reorderManifestCopy(nodes, record)

	// 3. Merge consecutive RUN instructions into one layer. A comment
	// between two RUNs stops the merge: the author separated them on purpose.
	merged := make([]*node, 0, len(nodes))
	for _, n := range nodes {
		if n.kind == kindBlank && len(merged) > 0 && merged[len(merged)-1].keyword == "RUN" {
			continue // blank between RUNs should not block merging
		}
		if n.kind == kindInstruction && n.keyword == "RUN" && !n.heredoc && len(merged) > 0 {
			prev := merged[len(merged)-1]
			if prev.kind == kindInstruction && prev.keyword == "RUN" && !prev.heredoc && prev.stage == n.stage {
				prev.args = strings.TrimSuffix(strings.TrimSpace(prev.args), ";") +
					" && " + strings.TrimSpace(n.args)
				record(n.line, "Merged RUN into the previous layer (one layer instead of two)")
				continue
			}
		}
		merged = append(merged, n)
	}
	nodes = merged

	// 4. Package-manager cache/flag fixes inside each RUN.
	for _, n := range nodes {
		if n.kind != kindInstruction || n.keyword != "RUN" || n.heredoc {
			continue
		}
		n.args = fixRunCommand(n, aggressive, record)
	}

	// 5. Aggressive-only: slimmer base images + Python bytecode env.
	if aggressive {
		nodes = applyAggressive(nodes, record)
	}

	return formatDockerfile(nodes), changes
}

func stripGeneratedHeader(nodes []*node) []*node {
	i := 0
	for i < len(nodes) && nodes[i].kind == kindComment &&
		(strings.Contains(nodes[i].raw, "Optimized by Docker Image Optimizer") ||
			strings.HasPrefix(nodes[i].raw, "# Review before shipping")) {
		i++
	}
	if i == 0 {
		return nodes
	}
	for i < len(nodes) && nodes[i].kind == kindBlank {
		i++
	}
	return nodes[i:]
}

// dependencyManifest returns the manifest file(s) to copy before a pure
// dependency-install RUN, or "" if the command is not one we recognize.
func dependencyManifest(runArgs string) string {
	lower := strings.ToLower(runArgs)
	if m := regexp.MustCompile(`pip3?\s+install[^;&|]*-r\s+(\S+)`).FindStringSubmatch(lower); m != nil {
		return m[1]
	}
	if m := regexp.MustCompile(`python3?\s+-m\s+pip\s+install[^;&|]*-r\s+(\S+)`).FindStringSubmatch(lower); m != nil {
		return m[1]
	}
	switch {
	case npmInstallRe.MatchString(lower):
		return "package*.json"
	case strings.Contains(lower, "yarn install"):
		return "package.json"
	case strings.Contains(lower, "pnpm install"):
		return "package.json"
	case strings.Contains(lower, "go mod download"):
		return "go.mod"
	case strings.Contains(lower, "bundle install"):
		return "Gemfile"
	case strings.Contains(lower, "composer install"):
		return "composer.json"
	case strings.Contains(lower, "cargo fetch"):
		return "Cargo.toml"
	}
	return ""
}

// isPureDependencyRun reports whether every shell segment is a dependency
// install (or package-manager housekeeping). Only then is it safe to move
// COPY . . after it: a RUN that also executes app code needs the source.
func isPureDependencyRun(runArgs string) bool {
	// Housekeeping-only steps (apt-get update) count as pure: they do not
	// need the source tree. The caller still requires a real dependency
	// manifest somewhere in the collected steps before reordering.
	sawStep := false
	for _, seg := range splitShellOps(runArgs) {
		s := strings.ToLower(strings.TrimSpace(seg))
		if s == "" {
			continue
		}
		switch {
		case dependencyManifest(s) != "" || aptInstallRe.MatchString(s) ||
			apkAddRe.MatchString(s) || pipInstallRe.MatchString(s) ||
			npmInstallRe.MatchString(s) || strings.Contains(s, "yarn install") ||
			strings.Contains(s, "pnpm install") || strings.Contains(s, "bundle install") ||
			strings.Contains(s, "composer install"):
			sawStep = true
		case strings.Contains(s, "apt-get update") || strings.Contains(s, "apt update") ||
			strings.Contains(s, "cache clean") || strings.Contains(s, "/var/lib/apt/lists"):
			sawStep = true
		default:
			return false
		}
	}
	return sawStep
}

func reorderManifestCopy(nodes []*node, record func(int, string, ...any)) []*node {
	for i, n := range nodes {
		if n.kind != kindInstruction || n.keyword != "COPY" {
			continue
		}
		srcs, dest, flags := copyParts(n.args)
		if _, fromStage := flags["from"]; fromStage || len(srcs) != 1 {
			continue
		}
		if srcs[0] != "." && srcs[0] != "./" {
			continue
		}
		// Collect the prefix of pure dependency-install RUN steps that
		// follows (apt-get update, pip install, ...). Stop at the first
		// step that needs the source tree, such as a build command:
		// COPY . . moves to just before that step, not after it.
		manifest := ""
		end := i + 1 // first index after the collected RUN steps
		for end < len(nodes) {
			next := nodes[end]
			if next.kind == kindBlank {
				end++
				continue
			}
			if next.kind != kindInstruction || next.keyword != "RUN" ||
				next.stage != n.stage || next.heredoc || !isPureDependencyRun(next.args) {
				break
			}
			if manifest == "" {
				manifest = dependencyManifest(next.args)
			}
			end++
		}
		if manifest == "" {
			continue
		}
		if dest == "" {
			dest = "./"
		}
		manifestNode := &node{
			kind: kindInstruction, keyword: "COPY",
			args: manifest + " " + dest, line: n.line, stage: n.stage,
		}
		// Rebuild: ... COPY manifest, install RUNs, COPY . ., rest
		out := make([]*node, 0, len(nodes)+1)
		out = append(out, nodes[:i]...)
		out = append(out, manifestNode)
		out = append(out, nodes[i+1:end]...)
		out = append(out, n)
		out = append(out, nodes[end:]...)
		record(n.line, "Moved COPY . . after dependency install and copied %s first, so code changes no longer bust the dependency cache", manifest)
		return reorderManifestCopy(out, record) // another stage may need it too
	}
	return nodes
}

var (
	aptInstallInsertRe = regexp.MustCompile(`(?i)\b(apt(?:-get)?\s+(?:-\S+\s+)*install)\b`)
	apkAddInsertRe     = regexp.MustCompile(`(?i)\b(apk\s+add)\b`)
	pipInstallInsertRe = regexp.MustCompile(`(?i)\b((?:pip3?|python3?\s+-m\s+pip)\s+install)\b`)
)

func fixRunCommand(n *node, aggressive bool, record func(int, string, ...any)) string {
	args := n.args
	lower := strings.ToLower(args)

	if aggressive && (strings.Contains(lower, "apt-get upgrade") || strings.Contains(lower, "dist-upgrade")) {
		var kept []string
		for _, seg := range splitShellOps(args) {
			s := strings.ToLower(seg)
			if strings.Contains(s, "apt-get upgrade") || strings.Contains(s, "dist-upgrade") || strings.Contains(s, "apt upgrade") {
				record(n.line, "Removed apt upgrade (pin a current base tag instead)")
				continue
			}
			kept = append(kept, strings.TrimSpace(seg))
		}
		if len(kept) > 0 {
			args = strings.Join(kept, " && ")
			lower = strings.ToLower(args)
		}
	}

	if aptInstallRe.MatchString(lower) && !strings.Contains(lower, "--no-install-recommends") {
		args = aptInstallInsertRe.ReplaceAllString(args, "$1 --no-install-recommends")
		record(n.line, "Added --no-install-recommends to apt install")
		lower = strings.ToLower(args)
	}
	if apkAddRe.MatchString(lower) && !strings.Contains(lower, "--no-cache") {
		args = apkAddInsertRe.ReplaceAllString(args, "$1 --no-cache")
		args = strings.ReplaceAll(args, " --update-cache", "")
		args = strings.ReplaceAll(args, " --update", "")
		record(n.line, "Added --no-cache to apk add")
		lower = strings.ToLower(args)
	}
	if pipInstallRe.MatchString(lower) && !strings.Contains(lower, "--no-cache-dir") {
		args = pipInstallInsertRe.ReplaceAllString(args, "$1 --no-cache-dir")
		record(n.line, "Added --no-cache-dir to pip install")
		lower = strings.ToLower(args)
	}

	// Cache cleanup must live in the same layer that created the cache,
	// which is exactly this RUN.
	if (strings.Contains(lower, "apt-get install") || strings.Contains(lower, "apt install") ||
		strings.Contains(lower, "apt-get update")) && !strings.Contains(lower, "/var/lib/apt/lists") {
		args += " && rm -rf /var/lib/apt/lists/*"
		record(n.line, "Appended apt list cleanup to the same layer")
		lower = strings.ToLower(args)
	}
	if npmInstallRe.MatchString(lower) && !strings.Contains(lower, "npm cache clean") {
		args += " && npm cache clean --force"
		record(n.line, "Appended npm cache clean to the same layer")
		lower = strings.ToLower(args)
	}
	if strings.Contains(lower, "yarn install") && !strings.Contains(lower, "yarn cache clean") {
		args += " && yarn cache clean"
		record(n.line, "Appended yarn cache clean to the same layer")
	}
	return args
}

func applyAggressive(nodes []*node, record func(int, string, ...any)) []*node {
	out := make([]*node, 0, len(nodes)+2)
	for i, n := range nodes {
		out = append(out, n)
		if n.kind != kindInstruction || n.keyword != "FROM" {
			continue
		}
		base, _ := parseFrom(n.args)
		repo, tag := splitImageRef(base)
		if newBase, ok := aggressiveBase(base, repo, tag); ok {
			n.args = strings.Replace(n.args, base, newBase, 1)
			record(n.line, "Base image %s -> %s (verify native dependencies still work)", base, newBase)
			repo, _ = splitImageRef(newBase)
		}
		// Python: stop writing .pyc files into the image at runtime.
		if repo == "python" && !stageHasEnv(nodes, i, "PYTHONDONTWRITEBYTECODE") {
			out = append(out, &node{
				kind: kindInstruction, keyword: "ENV", stage: n.stage, line: n.line,
				args: "PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1",
			})
			record(n.line, "Added PYTHONDONTWRITEBYTECODE/PIP_NO_CACHE_DIR env for Python")
		}
	}
	return out
}

func stageHasEnv(nodes []*node, fromIdx int, name string) bool {
	stage := nodes[fromIdx].stage
	for _, n := range nodes[fromIdx+1:] {
		if n.kind == kindInstruction && n.keyword == "FROM" {
			break
		}
		if n.stage == stage && n.keyword == "ENV" && strings.Contains(n.args, name) {
			return true
		}
	}
	return false
}

// aggressiveBase only rewrites plain version tags it fully understands
// (python:3.12, node:20, debian:bookworm). Anything exotic is left alone.
func aggressiveBase(base, repo, tag string) (string, bool) {
	if tag == "" || tag == "latest" || strings.Contains(base, "$") || strings.Contains(base, "@") {
		return "", false
	}
	if !regexp.MustCompile(`^[A-Za-z0-9.]+$`).MatchString(tag) {
		return "", false // already has a variant suffix like -slim or -fpm
	}
	var suffix string
	switch repo {
	case "python", "node", "ruby", "debian":
		suffix = "-slim"
	case "golang", "go", "nginx":
		suffix = "-alpine"
	default:
		return "", false
	}
	return strings.TrimSuffix(base, ":"+tag) + ":" + tag + suffix, true
}

// ---------------------------------------------------------------------------
// Formatter
// ---------------------------------------------------------------------------

func formatDockerfile(nodes []*node) string {
	var b strings.Builder
	b.WriteString("# Optimized by Docker Image Optimizer " + version + "\n")
	b.WriteString("# Review before shipping: build it and run your tests.\n\n")

	blankRun := 0
	for _, n := range nodes {
		switch n.kind {
		case kindBlank:
			blankRun++
			if blankRun <= 1 {
				b.WriteString("\n")
			}
		case kindComment:
			blankRun = 0
			b.WriteString(n.raw + "\n")
		default:
			blankRun = 0
			if n.heredoc {
				b.WriteString(n.raw + "\n")
				continue
			}
			if n.keyword == "RUN" && len(n.args) > 90 && strings.Contains(n.args, "&&") {
				parts := splitShellOps(n.args)
				for i, p := range parts {
					p = strings.TrimSpace(p)
					switch {
					case i == 0 && len(parts) > 1:
						fmt.Fprintf(&b, "RUN %s && \\\n", p)
					case i == len(parts)-1:
						fmt.Fprintf(&b, "    %s\n", p)
					default:
						fmt.Fprintf(&b, "    %s && \\\n", p)
					}
				}
				continue
			}
			if n.args == "" {
				b.WriteString(n.keyword + "\n")
			} else {
				b.WriteString(n.keyword + " " + n.args + "\n")
			}
		}
	}
	out := strings.TrimRight(b.String(), "\n") + "\n"
	return out
}

// splitShellOps splits a shell command on top-level &&, || and ; while
// respecting single/double quotes, so `echo "a && b"` stays one segment.
func splitShellOps(s string) []string {
	var parts []string
	var cur strings.Builder
	var quote rune
	escaped := false
	runes := []rune(s)
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		switch {
		case escaped:
			cur.WriteRune(r)
			escaped = false
		case r == '\\' && quote != '\'':
			cur.WriteRune(r)
			escaped = true
		case quote != 0:
			cur.WriteRune(r)
			if r == quote {
				quote = 0
			}
		case r == '\'' || r == '"':
			quote = r
			cur.WriteRune(r)
		case r == ';':
			parts = append(parts, cur.String())
			cur.Reset()
		case (r == '&' || r == '|') && i+1 < len(runes) && runes[i+1] == r:
			parts = append(parts, cur.String())
			cur.Reset()
			i++ // consume the second character of && / ||
		default:
			cur.WriteRune(r)
		}
	}
	if strings.TrimSpace(cur.String()) != "" {
		parts = append(parts, cur.String())
	}
	return parts
}

// ---------------------------------------------------------------------------
// Built-image inspection via the docker CLI (optional; everything else in
// this tool works without Docker installed).
// ---------------------------------------------------------------------------

func runImage(args []string) int {
	parsed, err := parseArgs(args, nil, nil)
	if err != nil || len(parsed.positional) == 0 {
		fmt.Fprintln(os.Stderr, "usage: dio image <image:tag>")
		return 2
	}
	image := parsed.positional[0]

	if _, err := exec.LookPath("docker"); err != nil {
		fmt.Fprintln(os.Stderr, "error: docker CLI not found on PATH.")
		fmt.Fprintln(os.Stderr, "The analyze/optimize commands work without Docker; image inspection needs it.")
		return 1
	}

	inspect, err := exec.Command("docker", "image", "inspect",
		"--format", "{{.Size}}|{{len .RootFS.Layers}}|{{.Config.User}}", image).Output()
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: cannot inspect %q (is it pulled/built locally?)\n", image)
		return 1
	}
	fields := strings.Split(strings.TrimSpace(string(inspect)), "|")
	sizeBytes, _ := strconv.ParseInt(fields[0], 10, 64)
	layerCount := ""
	user := ""
	if len(fields) > 1 {
		layerCount = fields[1]
	}
	if len(fields) > 2 {
		user = fields[2]
	}

	fmt.Printf("%s %s\n", bold("Image:"), image)
	fmt.Printf("Size: %s   Layers: %s   User: %s\n", humanBytes(sizeBytes), layerCount, orDefault(user, "(root - no USER set)"))

	history, err := exec.Command("docker", "history", "--no-trunc",
		"--format", "{{json .}}", image).Output()
	if err != nil {
		return 0 // size summary above is still useful
	}

	type historyRow struct {
		CreatedBy string `json:"CreatedBy"`
		Size      string `json:"Size"`
	}
	var rows []historyRow
	for _, line := range strings.Split(strings.TrimSpace(string(history)), "\n") {
		var row historyRow
		if json.Unmarshal([]byte(line), &row) == nil {
			rows = append(rows, row)
		}
	}
	// docker history is newest-first; show build order instead.
	for i, j := 0, len(rows)-1; i < j; i, j = i+1, j-1 {
		rows[i], rows[j] = rows[j], rows[i]
	}

	fmt.Println("\nLayers (build order):")
	for _, row := range rows {
		cmd := strings.TrimSpace(strings.TrimPrefix(row.CreatedBy, "/bin/sh -c "))
		cmd = strings.TrimPrefix(cmd, "#(nop) ")
		if len(cmd) > 72 {
			cmd = cmd[:69] + "..."
		}
		marker := ""
		if parseDockerSize(row.Size) >= 100*1024*1024 {
			marker = "  " + severityPaint("high", "<- large layer, start here")
		}
		fmt.Printf("  %10s  %s%s\n", row.Size, cmd, marker)
	}
	fmt.Println("\nTip: run `dio analyze Dockerfile` to find why the large layers are large.")
	return 0
}

func orDefault(s, fallback string) string {
	if strings.TrimSpace(s) == "" {
		return fallback
	}
	return s
}

func humanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGT"[exp])
}

// parseDockerSize parses docker history sizes like "1.23GB", "45.6MB", "0B".
func parseDockerSize(s string) int64 {
	s = strings.TrimSpace(s)
	m := regexp.MustCompile(`^([0-9.]+)\s*([a-zA-Z]+)$`).FindStringSubmatch(s)
	if m == nil {
		return 0
	}
	value, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return 0
	}
	multiplier := map[string]float64{
		"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12,
		"KIB": 1024, "MIB": 1024 * 1024, "GIB": 1024 * 1024 * 1024,
	}[strings.ToUpper(m[2])]
	return int64(value * multiplier)
}

// ---------------------------------------------------------------------------
// Self-test: a real test suite inside the single file, so `dio selftest`
// proves the tool works without needing a separate _test.go file.
// ---------------------------------------------------------------------------

func runSelfTest() int {
	passed, failed := 0, 0
	check := func(name string, ok bool) {
		if ok {
			passed++
			fmt.Printf("  %s %s\n", paint("32", "PASS"), name)
		} else {
			failed++
			fmt.Printf("  %s %s\n", paint("31;1", "FAIL"), name)
		}
	}
	hasRule := func(rep report, rule string) bool {
		for _, f := range rep.Findings {
			if f.Rule == rule {
				return true
			}
		}
		return false
	}

	fmt.Println(bold("Docker Image Optimizer self-test"))

	// Parser: continuations, stages, heredocs.
	df := parseDockerfile("FROM golang:1.22 AS build\nRUN go build \\\n    -o app .\nFROM alpine:3.19\nCOPY --from=build /app /app\n")
	check("parser sees two stages", len(df.stages) == 2 && df.stages[0].name == "build")
	check("parser joins line continuations", strings.Contains(df.instructions()[1].args, "-o app ."))
	heredoc := parseDockerfile("FROM alpine:3.19\nRUN <<EOF\napk add curl\nEOF\n")
	check("parser keeps heredoc body together", heredoc.instructions()[1].heredoc)

	// Analyzer: the demo file should trip the classic rules.
	rep := analyze(parseDockerfile(demoDockerfile), "demo", false)
	for _, rule := range []string{"large-base", "cache-busting-copy", "consecutive-run",
		"apt-recommends", "apt-lists-kept", "pip-cache", "secret-in-image", "root-user"} {
		check("analyzer flags "+rule, hasRule(rep, rule))
	}
	check("analyzer score is in range", rep.Score >= 0 && rep.Score < 70)

	clean := analyze(parseDockerfile(
		"FROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\n"+
			"RUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nUSER app\n"), "clean", false)
	check("analyzer gives a lean Dockerfile a high score", clean.Score >= 85)

	// Optimizer: transformations land, and running it twice changes nothing.
	optimized, changes := optimize(parseDockerfile(demoDockerfile), true)
	check("optimizer reports changes", len(changes) >= 5)
	check("optimizer swaps in slim base (aggressive)", strings.Contains(optimized, "python:3.12-slim"))
	check("optimizer adds --no-install-recommends", strings.Contains(optimized, "--no-install-recommends"))
	check("optimizer cleans apt lists in-layer", strings.Contains(optimized, "rm -rf /var/lib/apt/lists/*"))
	check("optimizer adds --no-cache-dir", strings.Contains(optimized, "pip install --no-cache-dir"))
	manifestAt := strings.Index(optimized, "COPY requirements.txt")
	installAt := strings.Index(optimized, "pip install")
	sourceAt := strings.Index(optimized, "COPY . .")
	check("optimizer copies manifest before install, source after",
		manifestAt >= 0 && manifestAt < installAt && installAt < sourceAt)
	check("optimizer merges RUN layers",
		analyze(parseDockerfile(optimized), "x", false).FinalStageLayers <
			analyze(parseDockerfile(demoDockerfile), "x", false).FinalStageLayers)

	again, _ := optimize(parseDockerfile(optimized), true)
	check("optimizer is idempotent", again == optimized)

	addOpt, _ := optimize(parseDockerfile("FROM alpine:3.19\nADD app.py /app.py\nADD bundle.tar.gz /opt/\n"), false)
	check("optimizer turns local ADD into COPY but keeps tar ADD",
		strings.Contains(addOpt, "COPY app.py") && strings.Contains(addOpt, "ADD bundle.tar.gz"))

	nodeOpt, _ := optimize(parseDockerfile(
		"FROM node:20\nWORKDIR /app\nCOPY . .\nRUN npm ci\nCMD [\"node\",\"index.js\"]\n"), false)
	check("optimizer handles npm manifest + cache clean",
		strings.Contains(nodeOpt, "COPY package*.json") && strings.Contains(nodeOpt, "npm cache clean --force"))

	// A build step after install needs the source: COPY . . must land
	// between the install and the build, not after both.
	nodeBuild, _ := optimize(parseDockerfile(
		"FROM node:20\nWORKDIR /app\nCOPY . .\nRUN npm ci\nRUN npm run build\n"), false)
	check("optimizer keeps build step after source copy",
		strings.Index(nodeBuild, "npm ci") < strings.Index(nodeBuild, "COPY . .") &&
			strings.Index(nodeBuild, "COPY . .") < strings.Index(nodeBuild, "npm run build"))
	check("analyzer flags cache-busting copy before npm install + build",
		hasRule(analyze(parseDockerfile(
			"FROM node:20\nCOPY . .\nRUN npm ci\nRUN npm run build\n"), "x", false), "cache-busting-copy"))

	// Helpers.
	check("splitImageRef handles registry ports",
		func() bool {
			r, t := splitImageRef("localhost:5000/team/python:3.12")
			return r == "python" && t == "3.12"
		}())
	check("splitShellOps respects quotes", len(splitShellOps(`echo "a && b" && ls`)) == 2)
	check("parseDockerSize parses GB/MB", parseDockerSize("1.5GB") == 1500000000 && parseDockerSize("0B") == 0)

	fmt.Printf("\n%d passed, %d failed\n", passed, failed)
	if failed > 0 {
		return 1
	}
	return 0
}
