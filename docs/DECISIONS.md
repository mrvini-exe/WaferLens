# Architecture Decision Records

> **Provenance.** Started on 2026-12-23. No earlier ADR file existed in the
> repository, so numbering begins at 001.

Format: context, decision, consequence. Newest last.

## ADR-001: Reconstruct the missing design docs instead of blocking
**Context.** `CLAUDE.md` refers to `ARCHITECTURE.md`, `ROADMAP.md` and `DECISIONS.md`; none existed locally or on the remote.
**Decision.** Write them from `CLAUDE.md` and the Phase 0-2 brief, each with a provenance note.
**Consequence.** If original documents turn up they win, and any conflict should be recorded here.

## ADR-002: Thin root `CMakeLists.txt` that delegates to `cpp/`
**Context.** The build commands in `CLAUDE.md` run `cmake -B build-debug` from the repo root, while the C++ project lives in `cpp/`.
**Decision.** The root file only enables testing and calls `add_subdirectory(cpp)`. `cpp/` also configures standalone.
**Consequence.** Documented commands work verbatim. `enable_testing()` must stay in the root file or `ctest --test-dir build-debug` finds no tests.

## ADR-003: Dependency ranges, with Quark kept separate
**Context.** Local Python is 3.14 on CPU; Colab ships its own CUDA torch.
**Decision.** `requirements.txt` uses lower bounds. The notebook installs only what Colab lacks. AMD Quark arrives in Phase 3.
**Consequence.** Colab never swaps its CUDA torch for another build. Exact versions used for a run are recorded in that run's report.

## ADR-004: Drop every copy of a map whose duplicates disagree on the label
**Context.** Identical maps with different labels mean at least one label is wrong.
**Decision.** Remove the whole group. Duplicates that agree keep their first copy. The hash covers shape and bytes.
**Consequence.** A few wafers are lost and no label is picked at random. Both counts go into the data report.
