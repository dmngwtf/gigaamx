# Changelog

## 0.5.0

### Benchmark

- `bench/`: a reproducible benchmark of Russian conversations built from open data. It has three sets: synthetic dialogues from Common Voice 17.0 (CC0), synthetic stereo calls, and 20 real calls from DataHive (CC BY 4.0). Each set has RTTM and reference text, plus a manifest with sources, licenses, sha256 hashes and the dev/test split. No audio is stored in the repository.
- Metrics: DER at a ±0.25 s collar and without one, and JER (pyannote.metrics). cpWER and tcpWER (MeetEval). Correct speaker count, time and peak memory. Confidence intervals come from a paired bootstrap over recordings.
- Baselines: pyannote 3.1 + GigaAM with words assigned by overlap, and gigastt 2.23.0. Each cleanup step also has an ablation.
- Threshold studies on dev for the phantom merge, speaker-count hint, speaker confidence and voice profiles. `bench.final` runs test once, on frozen settings, and logs each run.
- Private recordings: `$GIGAAMX_BENCH_PRIVATE` holds your own labeled recordings. Result files contain only aggregate numbers from them. `bench label` turns a transcript corrected in the window into benchmark files.
- `bench.relabel_lab`: traces of language-model speaker edits, acceptance gates evaluated from the traces without new model calls, a fix/break breakdown, an oracle ceiling and a one-shot test run.
- The tables in README.md, README.ru.md and docs/report.md are generated from `bench/results/*.json`.

### Window and CLI

- Correcting transcripts: move selected words to another speaker, merge speakers, undo and reset. Edits are kept with the transcript and survive a recount from the cache, unless the recount re-clusters the speakers.
- Doubtful words are underlined. A word counts as doubtful when the calibrated probability that its speaker is right falls below 0.70.
- Meeting summary: each speaker's share of speech, who interrupted whom, and the longest monologue.
- Name suggestions from forms of address and introductions, each with its quote. They are applied only after confirmation. No language model is involved.
- Voice profiles: opt-in and stored locally as embeddings, not audio. A profile matches at a cosine similarity of 0.70. One click deletes all profiles.
- Export to RTTM. The JSON export records the edits and whether the transcript was corrected by hand.

### Changed

- `--phantom-cosine` default lowered from 0.65 to 0.60, chosen on dev.
- README: a comparison with both baselines at the top, a list of what you need, and the app as a download from the releases page.

### Not enabled

- Speaker-count hint (`--speaker-hint`, off by default). It names the count that stays stable across clustering thresholds. On dev it was right more often than pyannote's own count, on test less often (55% vs 64% of recordings).
- Language-model speaker relabelling in the style of DiarizationLM. General-purpose models used zero-shot made cpWER worse on dev. The authors' locality gate (LG-TPST) and a gate on acoustic confidence made them harmless but gave no gain. The authors' fine-tuned DiarizationLM-Gemma-4-E4B-v2, run locally through MLX, improved cpWER on dev; on test it was on par with no relabelling (−0.07 and −0.04 points, intervals cover zero). The code stays in `gigaamx.llm` and `bench.relabel_lab`; the app and the CLI do not use it.
- Name suggestions from a language model were less precise than the rule-based ones on dev.
