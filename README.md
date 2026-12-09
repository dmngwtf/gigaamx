# gigaamx

English · [Русский: офлайн-расшифровка русской речи по говорящим](README.ru.md)

[![CI](https://github.com/dmngwtf/gigaamx/actions/workflows/ci.yml/badge.svg)](https://github.com/dmngwtf/gigaamx/actions/workflows/ci.yml)
![macOS 14+ Apple Silicon](https://img.shields.io/badge/macOS_14%2B-Apple_Silicon-lightgrey)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

gigaamx is offline Russian speech-to-text (ASR) with speaker diarization for Apple Silicon Macs (M1 and later). It runs [GigaAM](https://github.com/salute-developers/GigaAM) through MLX for recognition and [pyannote speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1) to work out who spoke when. It comes as a native macOS app, a CLI and a Python API.

Of the open tools we measured on the same Russian benchmark, gigaamx makes the fewest who-said-what errors. It was compared with the same two models joined by the WhisperX word rule, and with gigastt, another open GigaAM-based tool with speaker labels. The numbers are in [Comparison](#comparison).

On a MacBook Pro M4 Pro, a 25-minute meeting takes 81 seconds. After that, changing the speaker count, the names or the backchannel mode takes 0.2 seconds, because the expensive stages are cached. Audio never leaves the machine: after a one-time model download of about 930 MB, nothing needs the network.

Every step of the pipeline is measured on a benchmark of open Russian recordings in [`bench/`](bench), with thresholds chosen on a dev split and results reported on a held-out test split. Results that did not hold up are reported too, in [Benchmark](#benchmark) and [docs/report.md](docs/report.md).

<p align="center">
  <img src="docs/screenshot.png" width="820" alt="gigaamx macOS app: a Russian meeting transcript split by speaker, with history, speaker shares and re-count settings">
</p>

## Comparison

<!-- bench:headline:en -->
| Test split | gigaamx 0.5 | pyannote 3.1 + GigaAM, WhisperX word rule | gigastt 2.23 |
|---|---|---|---|
| Who said what, cpWER %: synthetic dialogues | **16.9** | 18.3 | 24.8 |
| Who said what, cpWER %: synthetic stereo calls | **25.6**; 6.4 with `--stereo-split` | 27.9 | 56.3 |
| Who spoke when, DER ±0.25 s %: real calls | **9.0** | **9.0** | 31.9 (9 of 10) |
| Who spoke when, DER ±0.25 s %: synthetic stereo calls | **11.5** | 15.0 | 29.1 |
| Speaker count right, % of recordings: real calls | **80.0** | 70.0 | 0.0 (9 of 10) |
<!-- /bench:headline:en -->

Lower is better except in the last row; the best result in each row is in bold. cpWER is the share of words that are misrecognized or given to the wrong speaker. DER is the share of time where the speaker is wrong.

The widest gap is with gigastt: on real calls gigaamx has about 3.5 times less timing error, and on stereo calls half as many word errors. Against the same two models without the extra steps, gigaamx gains from speaker cleanup and from giving words to the owner of the sentence. The difference is statistically solid for cpWER on synthetic dialogues (1.4 points) and DER on stereo calls (3.5 points); in the other rows the 95% interval touches zero. Without a collar, the plain pipeline has lower DER, by 1.3–2.7 points, because gigaamx merges short pauses inside a turn. All metrics with intervals are in [Benchmark](#benchmark).

## Example

```bash
gigaamx planning.m4a --names "Анна,Борис,Вера"
```

`planning.speakers.txt` (the dialogue is invented; the layout is what the tool writes):

```text
[00:00:00] Анна: Давайте начнём с релиза. Сборка готова, осталось пройти проверку в магазине приложений.

[00:00:07] Борис: Проверку подали вчера вечером. Обычно отвечают за сутки, так что к четвергу успеваем.

[00:00:15] Анна: Хорошо, тогда рассылку ставим на пятницу. (Вера: угу) Вера, тексты уже у тебя?

[00:00:21] Вера: Да, черновик есть. Не хватает скриншотов нового экрана оплаты.
```

The run report goes to stderr. This one is unedited, from a real 25-minute meeting with three participants:

```text
✓ Подготовка: 0,9 с
✓ Диаризация: 72,1 с
✓ Очистка: 0,0 с
✓ Распознавание: 7,3 с
✓ Выравнивание: 0,0 с
Готово: 25,1 мин записи за 80,3 с
Спикеры: 4 → 3
  • фантом → Спикер 1: голос похож (0,68); 48,5 с речи (3,8%)
наложения речи 6,5% · реакции слушателей: 6 (свёрнуты во вставки) · перескоков сглажено: 21, слов переназначено: 30
ASR v3_rnnt: 156 кусков, самый длинный 19,2 с
Фазы: Подготовка 0,9 с · Диаризация 72,1 с · Очистка 0,0 с · Распознавание 7,3 с · Выравнивание 0,0 с
```

pyannote found four speakers. The fourth had 48.5 s of speech (3.8%), and its voice embedding was 0.68 cosine-similar to Speaker 1, so the two were merged. Six «угу»-style reactions became inline asides. 21 speaker flips were smoothed, and 30 words were moved to the speaker who said most of their sentence. The CLI and the report are in Russian.

Since 0.5 the report also carries name suggestions with the quote they rest on, and a meeting summary. For the invented dialogue above it would add lines like these:

```text
Похоже, Спикер 3 — Вера: «Вера, тексты уже у тебя?»
Доля речи: Спикер 1 48%, Спикер 2 31%, Спикер 3 21%
Самый длинный монолог: Спикер 2, 1 мин 12 с
```

## Install

What you need:

- An Apple Silicon Mac (M1 or later) with macOS 14 or later. The oldest MLX and PyTorch wheels target 14.0. gigaamx has not been tried on 8 GB Macs: at its peak it takes up to 7 GB including GPU buffers.
- ffmpeg from [Homebrew](https://brew.sh): `brew install ffmpeg`.
- A free Hugging Face account. Once, you accept the terms of two pyannote models and create a token for the download, as described in [Models](#models).
- About 2.5 GB of disk: 1.6 GB for the app and 930 MB for the models.

### macOS app

Download `gigaamx-0.5.0-arm64.dmg` from the [releases page](https://github.com/dmngwtf/gigaamx/releases/latest) and drag gigaamx into Applications.

The app is ad-hoc signed and not notarized, so macOS blocks the first launch. Open System Settings → Privacy & Security and click Open Anyway. You only do this once.

You can also build the app yourself; a copy built on your Mac opens normally:

```bash
brew install ffmpeg uv
xcode-select --install            # Swift compiler for the launcher, if missing
git clone https://github.com/dmngwtf/gigaamx && cd gigaamx
scripts/build_app.sh --dmg        # dist/gigaamx.app and dist/gigaamx-<version>-arm64.dmg
```

The bundle carries its own Python 3.12 with all dependencies and a small Swift launcher that shows the UI in a WKWebView. The .dmg is 723 MB. ffmpeg still comes from Homebrew.

To transcribe, drop a recording onto the window or the Dock icon, or press ⌘O. Past transcripts stay in the history on the left. Clicking a timestamp plays the audio from there, and ⌘F searches the dialogue. [Correcting a transcript](#correcting-a-transcript) covers editing.

On first launch the app checks for ffmpeg and the models. If the models are missing, it shows the two pyannote links from the next section, a field for a Hugging Face token and a download button. The token is used only for the download and is not stored. The history is a SQLite database in `~/.local/share/gigaamx/history`, and the server log is `~/Library/Logs/gigaamx/server.log`.

### CLI and Python API

```bash
brew install ffmpeg uv
uv tool install git+https://github.com/dmngwtf/gigaamx
```

This puts `gigaamx` and `gigaamx-download` on your `PATH`. To work from a clone instead, run `git clone https://github.com/dmngwtf/gigaamx && cd gigaamx && uv sync` and prefix the commands below with `uv run`.

### Models

The pyannote models are gated. Open both pages while signed in and click "Agree and access repository". Access is granted immediately.

- [pyannote/speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1)
- [pyannote/segmentation-3.0](https://hf.co/pyannote/segmentation-3.0)

Create a token of type Read at [hf.co/settings/tokens](https://hf.co/settings/tokens). A fine-grained token also works if you enable "Read access to contents of all public gated repos you can access". Then download the weights:

```bash
HF_TOKEN=hf_... gigaamx-download
```

The download contains GigaAM v3 RNNT (890 MB), GigaAM VAD, pyannote segmentation and the WeSpeaker speaker-embedding model. `hf auth login` works instead of `HF_TOKEN`. The token is needed only for this step. `gigaamx-download --model v4_rnnt` fetches GigaAM v4 (476 MB) instead of v3.

Models are looked up in `$GIGAAMX_MODELS`, then in `./models` at the root of a clone, then in `~/.local/share/gigaamx/models`. The app and a `uv tool install` copy have no clone, so unless `$GIGAAMX_MODELS` is set they use `~/.local/share/gigaamx/models`, and models downloaded into a clone are invisible to them.

## Usage

```bash
gigaamx meeting.m4a                        # speaker count is detected
gigaamx meeting.m4a -n 3                   # exact speaker count
gigaamx meeting.m4a -p meeting --names "Анна,Борис,Вера" -f md
gigaamx call.mp3 -p call --stereo-split    # call recording, one speaker per channel
gigaamx *.m4a -f all -o ~/transcripts      # batch: a broken file does not stop the rest
gigaamx ui                                 # the app's window, in a browser
```

Any file ffmpeg can read works as input, video included: the first audio track is used. Results are written next to the input as `<name>.speakers.txt`, `.json` and `.srt` unless you pass `-o` or `-f`. Speakers without a name are labelled `Спикер 1`, `Спикер 2` and so on, in order of first appearance. `gigaamx ui` serves the window on `127.0.0.1` only.

From Python:

```python
from gigaamx import Config, Transcriber

cfg = Config.from_preset("meeting", num_speakers=3, backchannels="drop")
result = Transcriber(cfg).run("meeting.m4a")
for u in result.utterances:
    print(f"{u.start:8.1f}  {u.speaker}: {u.text}")
result.export(formats=["md", "json"])
```

| Preset | Recording | Speakers |
|---|---|---|
| `auto` (default) | unknown | detected |
| `call` | phone call | up to 2 |
| `interview` | interview | 2–3 |
| `meeting` | meeting | 2 or more |

| Format | Content |
|---|---|
| `txt` | `[hh:mm:ss] Speaker: text`, one paragraph per utterance |
| `md` | speaker in bold with a timestamp, file name as the title |
| `json` | utterances with word timestamps, `overlap` flags on words spoken over someone else, asides, the full report and config |
| `srt` | subtitles prefixed with the speaker, at most 7 s and 84 characters per cue |

The window can also export RTTM, the standard speaker-turn format used by diarization benchmarks.

The flags below all recompute from the cache. Run `gigaamx --help` for the full list.

| Flag | Default | Effect |
|---|---|---|
| `-n`, `--min-speakers`, `--max-speakers` | from preset | Exact count or bounds. `-n` turns off phantom merging. |
| `--backchannels compact\|drop\|keep` | `compact` | Short reactions such as «угу» or «да-да» become an inline aside, are removed, or stay as separate turns. `drop` only removes them in the middle of someone else's monologue. |
| `--threshold` | 0.7046 | pyannote 3.1 clustering threshold. A higher value gives fewer speakers. |
| `--phantom-cosine` | 0.60 | Voice similarity needed to merge a phantom into another speaker. |
| `--phantom-share` | 0.10 | Share of speech below which a speaker becomes a phantom candidate. |
| `--no-phantoms` | | Keep every speaker pyannote found. |
| `--speaker-hint` | off | Add the speaker count the voices point to, from how stable each count is across clustering thresholds. Off because on test it was right less often than pyannote's own count. |

Other flags: `--model v3_rnnt|v3_ctc|v4_rnnt|v4_ctc`, `--device mps|cpu` for diarization, `--no-cache` to recompute everything, `--download-models`, `-q`.

## Correcting a transcript

The window shows the transcript word by word, so a wrong speaker can be fixed by hand.

- **Move words.** Select words and pick a speaker from the menu that opens.
- **Speaker menu.** Click a speaker's name to rename them, merge them into another speaker, or save their voice.
- **Doubtful words.** Words whose speaker is likely wrong are underlined with dots. Click one to move it.
- **History.** Edits are listed above the transcript with Отменить (undo) and Сбросить (reset). A recount with another backchannel mode or new names keeps them. A recount that re-clusters speakers (count, recording type, stereo mode) drops them, and the notice offers Вернуть to bring the previous version back.
- **Summary (Сводка).** Each speaker's share of speech, who interrupted whom, and the longest monologue.
- **Names.** A suggestion such as «Похоже, Спикер 2 — Вера» comes with the quote it rests on. Clicking the quote plays that moment. Nothing is renamed until you accept. Suggestions come from forms of address («Вера, ...») and introductions («меня зовут ...»), not from a language model.
- **Voice profiles.** They are off by default; turn on Голоса → Узнавать по голосу. Saving a voice stores the speaker's average voice embedding, not audio, in `~/.local/share/gigaamx/voices.json`, readable by your user only. Узнать голоса matches the speakers of the open transcript to saved voices at cosine similarity 0.70 or more. Забыть все deletes the file.
- **Export.** TXT, MD, SRT, JSON or RTTM. An edited transcript's JSON carries the list of edits and `"labeling": "manual-corrected"`.

How the doubtful-word flag works: for each word, gigaamx compares the voice under it with every speaker's average voice. The margin is the similarity to the assigned speaker minus the best of the others. A logistic model turns the margin and an overlap flag into the probability that the speaker is right. Below 0.70 a word counts as doubtful. The coefficients were fitted on dev and frozen.

### Adding your own recordings to the benchmark

Your own labeled recordings go into a private set that stays outside the repository. Correct a transcript in the window, export Данные · JSON, then run:

```bash
export GIGAAMX_BENCH_PRIVATE=~/gigaamx-private
uv run python -m bench label transcript.json recording.m4a --split dev
uv run python -m bench run --split dev --sets private
```

`bench label` copies the audio to that folder and writes `<id>.rttm`, `<id>.ref.json` and `<id>.meta.json` next to it. The metadata marks the labels as `manual-corrected`. Recordings meant for the final evaluation go in with `--split test` and are scored only by `bench.final`. Labels made from scratch in another tool go into the same folder as `<id>.<audio>`, `<id>.rttm` and an optional `<id>.ref.json`, with `{"labeling": "manual-scratch"}` in `<id>.meta.json`. Result files list private recordings only in aggregate numbers.

## How it works

The pipeline runs five stages. They have the same names as the stages in the report.

1. Prepare (`Подготовка`): ffmpeg decodes the first audio track to 16 kHz mono 16-bit PCM aligned to container timestamps (`aresample=async=1:first_pts=0`).
2. Diarize (`Диаризация`): pyannote segmentation-3.0 and WeSpeaker ResNet34 embeddings run on MPS, and the features are cached. Agglomerative clustering then produces the speaker turns.
3. Clean up (`Очистка`): phantom speakers are merged. Turns shorter than 0.1 s are dropped, and A–B–A flips where B lasts under 0.25 s are smoothed out.
4. Recognize (`Распознавание`): GigaAM VAD cuts speech into 1–20 s chunks, and GigaAM RNNT on MLX returns words with timestamps. Silent chunks are skipped. Chunks denser than 30 characters per second are dropped as hallucinations, and loops of repeated words are collapsed.
5. Align (`Выравнивание`): each word gets the speaker whose turn covers it. A fragment of up to three words that switches speaker mid-sentence goes back to whoever said most of that sentence. Reactions become asides, and overlapping speech is marked.

The cache lives in `~/.cache/gigaamx/<hash>/`, or in `$GIGAAMX_CACHE` if set. The hash is taken from the file content, so renaming a recording keeps its cache and editing the audio resets it. Three things are stored: the decoded WAV, the pyannote features, and the raw GigaAM words before filtering. Everything downstream, edits included, is recomputed on each run in under 0.1 s.

While pyannote is still loaded, the first run also clusters the variants you are likely to try next. These are the automatic count, the detected count ±2, and the preset bounds. A new `--threshold` re-clusters from the cached embeddings once and is then cached too. A 25-minute recording uses about 50 MB of cache, mostly the WAV.

### Why not raw GigaAM + pyannote, or WhisperX?

- Stock pyannote recomputes segmentation and embeddings each time you change `num_speakers`. In the run above that is 72 of the 81 seconds. gigaamx caches those features and only re-clusters. `tests/test_golden_pyannote.py` checks that the turns and speaker embeddings match `SpeakerDiarization.apply` from pyannote.audio 4.2.
- pyannote 3.1 can split one person into two. A short fragment like «ага» or «угу» holds too little audio for a stable voice embedding. gigaamx compares each low-share speaker's centroid embedding with the confirmed speakers and merges it at a cosine similarity of 0.60 or more. If a speaker has fewer than three embeddings, the neighbouring turns decide where it goes. Every merge appears in the report with its similarity.
- VBR MP3 and M4A files can decode with slightly different timing in different libraries, and then the diarization turns and the ASR words drift apart. Here, ffmpeg decodes the file once, and both models read the same 16 kHz array.
- WhisperX is built on faster-whisper, whose CTranslate2 backend has no Apple GPU support. On a Mac, recognition runs on the CPU, and word timestamps come from a separate wav2vec2 alignment model. gigaamx runs GigaAM on the GPU through MLX, and GigaAM returns word timestamps itself. pyannote runs on MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`. If an MPS operation still fails, it retries on the CPU and notes this in the report.
- With `--stereo-split`, a call recorded with one person per channel is transcribed channel by channel instead of being diarized as a mix. A word is dropped when its own channel is more than 6 dB quieter than the other channel at the same moment, which means it is the other side's echo. If the channels don't look like a call, gigaamx falls back to diarization and says so.

## Benchmark

### Data

We found no open Russian conversational corpus that has both speaker turns and per-speaker transcripts under a license that allows reuse. The sources we checked are listed in [docs/report.md](docs/report.md#data). The benchmark is therefore built from three sets:

- **Synthetic dialogues.** Short read clips from [Common Voice 17.0](https://commonvoice.mozilla.org/datasets) Russian (CC0) are placed on a timeline of 2–5 speakers. Each recipe sets the rate of turns, overlaps and backchannels and whether one participant stays almost silent. The reference is exact.
- **Synthetic stereo calls.** The same, with one speaker per channel and a quiet echo of the other side.
- **Real calls.** 20 unscripted phone calls from [DataHive](https://huggingface.co/datasets/datahiveai/russian-conversations-sample) (CC BY 4.0), one participant per channel. Who spoke when comes from GigaAM VAD on each channel. The text is GigaAM run on each channel, not corrected by hand. Absolute cpWER on this set is therefore not reported, only differences between systems that use the same recognizer.

No audio is stored in the repository. [`bench/manifest.json`](bench/manifest.json) lists each source with a pinned revision and license, and each recording with its sha256 and dev/test split. `python -m bench build` downloads about 0.8 GB and rebuilds the same files.

<!-- bench:data:en -->
| Set | Split | Recordings | Hours | Speakers | Reference | License |
|---|---|---|---|---|---|---|
| synthetic | dev | 32 | 1.31 | 2–5 | exact (synthetic) | CC0-1.0 |
| synthetic | test | 32 | 1.27 | 2–5 | exact (synthetic) | CC0-1.0 |
| synthetic stereo calls | dev | 12 | 0.31 | 2 | exact (synthetic) | CC0-1.0 |
| synthetic stereo calls | test | 12 | 0.30 | 2 | exact (synthetic) | CC0-1.0 |
| real calls (DataHive) | dev | 10 | 1.40 | 2 | who-when: per-channel VAD; text: GigaAM per channel, uncorrected | CC-BY-4.0 |
| real calls (DataHive) | test | 10 | 1.62 | 2 | who-when: per-channel VAD; text: GigaAM per channel, uncorrected | CC-BY-4.0 |
<!-- /bench:data:en -->

Synthetic speakers are split into dev and test by speaker, so no voice appears in both. Real calls are split by call. The DataHive card counts 17 speakers across its 20 calls, so some voices may appear in both splits. Every threshold in this release was chosen on dev. The test split was run once, on settings frozen in a commit, and every test run is logged in `bench/results/test_runs.jsonl`.

### Metrics

- **DER** (diarization error rate): missed speech, false alarm and speaker confusion as a share of reference speech. It is reported with a ±0.25 s collar around reference boundaries and without one, alongside **JER** (Jaccard error rate). All three come from pyannote.metrics.
- **cpWER** (concatenated minimum-permutation word error rate) joins each speaker's words and finds the best mapping of system speakers to reference speakers. It counts recognition and speaker-attribution errors together. **tcpWER** also requires each word to fall within 5 s of its reference time. Both come from [MeetEval](https://github.com/fgnt/meeteval).
- **Speaker count**: the share of recordings where the system found the right number of speakers.
- Text is normalized by one function, `bench/normalize.py`, for both reference and hypothesis: lower case, ё → е, digits spelled out, punctuation removed.
- The intervals are 95% bootstrap intervals over recordings, with 2000 resamples; differences are paired on the same recordings. With 10–32 recordings per set they are wide, and on the real calls they rest on 10 recordings.

### Results on test

<!-- bench:main:en -->
| Set | System | DER, collar ±0.25 s | DER, no collar | JER | cpWER | tcpWER | Speaker count right |
|---|---|---|---|---|---|---|---|
| real calls (DataHive) | gigaamx 0.5 (defaults) | 9.0 (5.5…18.7) | 19.5 (15.7…29.0) | 16.7 (8.2…29.3) | — | — | 80.0 |
| real calls (DataHive) | pyannote 3.1 + GigaAM, word by overlap | 9.0 (4.9…18.1) | 16.8 (12.4…25.8) | 14.6 (6.3…27.3) | — | — | 70.0 |
| real calls (DataHive) | gigastt --diarization (9 of 10) | 31.9 (22.8…46.1) | 47.1 (38.0…59.2) | 33.8 (24.5…45.3) | — | — | 0.0 |
| real calls (DataHive) | gigaamx --stereo-split | 16.6 (13.4…21.1) | 27.6 (24.3…33.0) | 19.0 (16.2…22.0) | — | — | 100.0 |
| real calls (DataHive) | gigaamx, all cleanup off | 10.7 (7.0…19.9) | 19.4 (15.4…28.4) | 17.6 (9.2…30.1) | — | — | 60.0 |
| synthetic stereo calls | gigaamx 0.5 (defaults) | 11.5 (5.8…18.7) | 20.7 (14.5…28.3) | 19.0 (9.3…30.6) | 25.6 (13.4…40.4) | 25.8 (13.6…40.5) | 91.7 |
| synthetic stereo calls | pyannote 3.1 + GigaAM, word by overlap | 15.0 (8.6…22.2) | 22.4 (15.8…29.8) | 20.8 (10.8…32.1) | 27.9 (15.3…42.1) | 28.3 (15.4…42.7) | 91.7 |
| synthetic stereo calls | gigastt --diarization | 29.1 (18.7…39.1) | 39.2 (28.5…49.2) | 45.2 (28.6…60.6) | 56.3 (37.7…72.2) | 56.9 (38.1…72.8) | 33.3 |
| synthetic stereo calls | gigaamx --stereo-split | 9.3 (6.7…12.8) | 17.7 (14.4…21.9) | 10.0 (7.4…13.1) | 6.4 (3.4…10.7) | 6.4 (3.4…10.7) | 100.0 |
| synthetic stereo calls | gigaamx, all cleanup off | 13.6 (7.4…21.0) | 21.6 (15.1…29.1) | 20.6 (10.6…32.2) | 27.8 (15.4…42.1) | 28.0 (15.5…42.2) | 83.3 |
| synthetic | gigaamx 0.5 (defaults) | 8.7 (6.5…11.2) | 17.8 (15.3…20.3) | 17.7 (12.4…23.7) | 16.9 (12.8…21.5) | 17.2 (13.0…22.1) | 59.4 |
| synthetic | pyannote 3.1 + GigaAM, word by overlap | 8.8 (6.3…11.5) | 16.5 (13.9…19.3) | 17.7 (12.3…23.7) | 18.3 (13.9…23.1) | 18.6 (14.1…23.7) | 62.5 |
| synthetic | gigastt --diarization | 11.5 (7.9…15.8) | 22.1 (18.4…26.5) | 17.4 (11.1…24.6) | 24.8 (17.8…33.6) | 25.6 (18.5…34.5) | 15.6 |
| synthetic | gigaamx, all cleanup off | 9.3 (6.8…11.9) | 17.3 (14.8…20.0) | 18.1 (12.7…24.2) | 18.0 (13.7…22.9) | 18.4 (13.9…23.4) | 59.4 |
<!-- /bench:main:en -->

Paired difference between each baseline and gigaamx on the same recordings; a positive value means the baseline is worse:

<!-- bench:compare:en -->
| Set | System | ΔDER ±0.25 s vs gigaamx | ΔDER, no collar | ΔcpWER vs gigaamx |
|---|---|---|---|---|
| real calls (DataHive) | pyannote 3.1 + GigaAM, word by overlap | -0.0 (-2.0…+1.1) | -2.7 (-4.6…-1.6) | +1.6 (-0.0…+2.6) |
| real calls (DataHive) | gigastt --diarization | +20.7 (+15.5…+27.8) | +25.3 (+20.4…+31.5) | — |
| synthetic stereo calls | pyannote 3.1 + GigaAM, word by overlap | +3.5 (+1.6…+5.6) | +1.6 (-0.1…+3.7) | +2.3 (-0.3…+6.4) |
| synthetic stereo calls | gigastt --diarization | +17.5 (+10.4…+25.9) | +18.4 (+11.9…+25.6) | +30.7 (+16.9…+46.2) |
| synthetic | pyannote 3.1 + GigaAM, word by overlap | +0.1 (-0.5…+0.7) | -1.3 (-2.0…-0.4) | +1.4 (+0.4…+2.8) |
| synthetic | gigastt --diarization | +2.8 (-1.0…+7.2) | +4.3 (+0.7…+8.5) | +7.9 (-0.4…+17.4) |
<!-- /bench:compare:en -->

gigaamx has lower cpWER than the naive baseline on the synthetic dialogues and lower DER at the ±0.25 s collar on the synthetic stereo calls. Without a collar the naive baseline has the lower DER, by 2.7 points on the real calls and 1.3 on the synthetic dialogues; that is the cost of gap merging, shown in the next table.

The naive baseline runs the same pyannote 3.1 and GigaAM and gives each word the speaker whose turn overlaps it most, as WhisperX does. [gigastt](https://github.com/ekhodzitsky/gigastt) 2.23.0 runs GigaAM v3 in ONNX with its own WeSpeaker clustering. It refuses audio longer than 30 minutes, so one real call is missing from its rows.

### What each step contributes

Each row turns one step off and keeps the rest. A positive Δ means the metric gets worse without the step, so the step helps.

<!-- bench:ablation:en -->
| Set | Step | ΔDER when off | ΔcpWER when off |
|---|---|---|---|
| real calls (DataHive) | phantom merging (voice + context) | +0.8 (+0.0…+1.4) | +1.2 (+0.0…+2.0) |
| real calls (DataHive) | phantom merging by voice | +0.8 (+0.0…+1.4) | +1.2 (+0.0…+2.0) |
| real calls (DataHive) | phantom merging by context | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| real calls (DataHive) | micro-turn removal (<0.1 s) | -0.0 (-0.1…+0.1) | +0.0 (-0.3…+0.2) |
| real calls (DataHive) | A–B–A flip smoothing | +0.0 (-0.0…+0.0) | -0.0 (-0.0…+0.0) |
| real calls (DataHive) | gap merging (≤0.5 s) | +0.9 (+0.4…+1.3) | +0.1 (-0.0…+0.2) |
| real calls (DataHive) | words back to sentence owner | +0.0 (+0.0…+0.0) | +0.1 (-0.2…+0.2) |
| real calls (DataHive) | backchannels as asides (vs separate turns) | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| real calls (DataHive) | backchannels dropped (vs asides) | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| real calls (DataHive) | all of the above | +1.7 (+0.5…+2.4) | +1.3 (-0.0…+2.3) |
| real calls (DataHive) | stereo mode (vs mono diarization) | +7.6 (+0.7…+11.0) | -18.0 (-30.8…-11.3) |
| synthetic stereo calls | phantom merging (voice + context) | +0.8 (+0.0…+2.5) | +1.8 (+0.0…+5.7) |
| synthetic stereo calls | phantom merging by voice | +0.8 (+0.0…+2.5) | +1.8 (+0.0…+5.7) |
| synthetic stereo calls | phantom merging by context | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic stereo calls | micro-turn removal (<0.1 s) | -0.1 (-0.2…-0.0) | +0.0 (+0.0…+0.0) |
| synthetic stereo calls | A–B–A flip smoothing | +0.0 (+0.0…+0.1) | +0.0 (+0.0…+0.0) |
| synthetic stereo calls | gap merging (≤0.5 s) | +1.3 (+0.8…+1.7) | +0.1 (+0.0…+0.2) |
| synthetic stereo calls | words back to sentence owner | +0.0 (+0.0…+0.0) | +0.3 (-0.5…+1.4) |
| synthetic stereo calls | backchannels as asides (vs separate turns) | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic stereo calls | backchannels dropped (vs asides) | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic stereo calls | all of the above | +2.0 (+0.8…+4.0) | +2.2 (-0.2…+6.0) |
| synthetic stereo calls | stereo mode (vs mono diarization) | -2.3 (-9.4…+4.0) | -19.2 (-34.4…-6.4) |
| synthetic | phantom merging (voice + context) | +0.3 (+0.0…+0.9) | +0.6 (+0.0…+2.0) |
| synthetic | phantom merging by voice | +0.3 (+0.0…+0.9) | +0.6 (+0.0…+2.0) |
| synthetic | phantom merging by context | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic | micro-turn removal (<0.1 s) | +0.0 (-0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic | A–B–A flip smoothing | +0.0 (+0.0…+0.0) | +0.1 (-0.0…+0.4) |
| synthetic | gap merging (≤0.5 s) | +0.3 (+0.2…+0.4) | +0.1 (+0.0…+0.4) |
| synthetic | words back to sentence owner | +0.0 (+0.0…+0.0) | +0.5 (+0.1…+0.9) |
| synthetic | backchannels as asides (vs separate turns) | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic | backchannels dropped (vs asides) | +0.0 (+0.0…+0.0) | +0.0 (+0.0…+0.0) |
| synthetic | all of the above | +0.5 (+0.2…+1.1) | +1.1 (+0.2…+2.4) |
<!-- /bench:ablation:en -->

### Product features

<!-- bench:product:en -->
| Feature | Metric (test) | Value |
|---|---|---|
| Speaker-count hint | top-1 correct, recordings (42) | 54.8 (38.1…71.4) |
|  | pyannote's own count | 64.3 (50.0…78.6) |
|  | right count among «likely» and «possible» | 69.0 (54.8…81.0) |
| Speaker confidence | calibration error (ECE), words (17085) | 0.8 |
|  | words flagged doubtful / their speaker error | 6.8 / 36.3 |
|  | speaker error of the other words | 3.4 |
| Meeting summary | speech-share error, p.p.: synthetic | 6.2 (4.2…8.8) |
|  | interruptions found / correct (±1 s, who and whom): synthetic | 57.8 / 62.7 |
|  | longest monologue found: synthetic | 65.6 (50.0…81.2) |
|  | speech-share error, p.p.: real calls (DataHive) · stereo mode | 3.2 (1.6…5.5) |
|  | interruptions found / correct (±1 s, who and whom): real calls (DataHive) · stereo mode | 17.9 / 67.4 |
|  | speech-share error, p.p.: real calls (DataHive) | 6.6 (1.8…14.0) |
|  | interruptions found / correct (±1 s, who and whom): real calls (DataHive) | 30.1 / 46.8 |
| Names from the text | correct of suggested · correct of named speakers: rules | 2/4 · 2/7 |
|  | correct of suggested · correct of named speakers: qwen3.8-flash | 2/9 · 2/7 |
| Voice profiles | own voice recognised / stranger accepted, at cosine 0.70 (113) | 100.0 / 0.02 |
<!-- /bench:product:en -->

### What did not work

- **Speaker-count hint.** On dev it picked the right count more often than pyannote's own choice (79% vs 71% of recordings); on test less often (55% vs 64%; paired difference −9.5 points, 95% CI −23.8…+4.8). It is off by default and kept behind `--speaker-hint`.
- **LLM speaker relabelling** in the style of DiarizationLM. General-purpose models used zero-shot rewrote long spans the acoustics were sure about, and made cpWER worse on dev. The authors' locality gate (LG-TPST, edits only on runs of up to 5 words) and a gate on acoustic confidence made them harmless, with no gain. The authors' fine-tuned DiarizationLM-Gemma-4-E4B-v2, run locally, improved cpWER on dev under every gate. On test the chosen setup was on par with no relabelling, with intervals covering zero, so it is not in the product. Details are in the [report](docs/report.md) (Russian).
- **LLM name suggestions.** Language models often gave a name to the person who said it instead of the person addressed. On dev the best model was right in 5 of 10 suggestions and the rules in 4 of 4; on test, 2 of 9 against 2 of 4. The product uses rules. With 7 named speakers per split, these counts are small.
- **Interruptions on real calls.** On mono mixes of real calls the summary found 30% of the interruptions, and 47% of those it reported were right. Even on the synthetic dialogues it found 58% at 63% precision. Treat the interruption counts as a rough signal.
- **Cleanup steps without effect.** Context-based phantom merging, micro-turn removal, flip smoothing and the backchannel modes changed DER and cpWER by at most 0.15 points on test, with intervals at or around zero. Micro-turn removal even made DER on the stereo calls 0.07 points worse. These steps were on by default in 0.4 and still are, for readability; the benchmark gives no metric reason to keep them.
- **Gap merging** lowers DER at the ±0.25 s collar by 0.3–1.3 points and raises DER without a collar by about 0.8 points on the real calls and the synthetic dialogues, so its effect depends on how DER is measured.
- **Stereo mode on the real calls** cut cpWER but raised DER by 7.6 points against mono diarization. Part of the cpWER gain is the reference bias described in [Limitations](#limitations).

ΔcpWER on dev, p.p.: real calls / synthetic. Bold marks the setup picked by the rule written down before the run.

<!-- bench:relabel:en -->
| Model | Method | All edits | Runs ≤ 5 words (LG-TPST) | Doubtful words only | Both |
|---|---|---|---|---|---|
| qwen3.5-9b | rewrite text | +0.79 / +6.74 | +0.03 / -0.01 | +0.06 / 0.00 | +0.06 / -0.15 |
| qwen3.8-flash | rewrite text | +4.76 / +14.24 | -0.03 / +0.98 | -0.27 / -0.08 | -0.12 / -0.10 |
| deepseek-v4-flash | rewrite text | +5.42 / +19.22 | +0.68 / +1.16 | +0.37 / +0.29 | +0.17 / -0.03 |
| qwen3.5-9b | ask about doubtful span | -0.08 / +0.39 | -0.08 / +0.39 | -0.09 / +0.39 | -0.09 / +0.39 |
| qwen3.8-flash | ask about doubtful span | 0.00 / -0.10 | 0.00 / +0.16 | 0.00 / -0.10 | 0.00 / +0.16 |
| deepseek-v4-flash | ask about doubtful span | -0.18 / +0.44 | -0.05 / +0.43 | -0.18 / +0.44 | -0.05 / +0.43 |
| DiarizationLM-Gemma-4-E4B-v2 | authors' format | -0.24 / -0.15 | **-0.53 / -0.15** | -0.34 / -0.22 | -0.23 / -0.22 |
<!-- /bench:relabel:en -->

The chosen setup on test, one run:

<!-- bench:relabeltest:en -->
| Set (test) | cpWER before | cpWER after | Δ, p.p. (95% CI) | Words relabelled |
|---|---|---|---|---|
| real calls (DataHive) | — | — | -0.07 (-0.47…+0.15) | 89 |
| synthetic | 16.89 | 16.85 | -0.04 (-0.24…+0.19) | 17 |
<!-- /bench:relabeltest:en -->

The LLM runs used cheap models through OpenRouter on the open data only, for about $0.11 in all, by the usage counts OpenRouter returned. The authors' DiarizationLM model ran locally. The product calls no language model.

### Reproduce

```bash
uv sync                                          # the bench group is installed by default
uv run python -m bench build                     # downloads open data, ~0.8 GB
uv run python -m bench run --split dev
uv run python -m bench.study phantom             # or hint, confidence, names, summary, profiles
uv run python -m bench.final --final             # test, once, on frozen settings
uv run python -m bench tables                    # rewrites the tables in README, README.ru and docs/report.md
```

## Speed and memory

Test setup: MacBook Pro with M4 Pro and 24 GB, macOS 26.5, Python 3.12.15, torch 2.15.0, MLX 0.32.5, pyannote.audio 4.2.0 and gigaam-mlx 0.4.1. The settings were GigaAM v3 RNNT and preset `auto`. The input was a 25.1-minute m4a meeting with three participants. Times are wall-clock times from `/usr/bin/time -l` for the whole command.

| Run | Time | Notes |
|---|---|---|
| First run, empty cache | 81 s | Median of 3 runs (81, 82, 96 s), about 18× real time. Diarization takes 72 s on MPS, recognition 7 s. |
| Re-run with another `-n`, `--names`, `--backchannels`, preset or format | 0.17 s | Every stage comes from the cache. |
| Re-run with a new `--threshold` | 13.7 s, then 0.18 s | Re-clustering from the cached embeddings. |
| Re-run with `--model v4_rnnt` vs `v3_rnnt` | 5.1 s vs 7.0 s | New recognition, diarization from the cache. Peak RSS 1.0 GB vs 1.5 GB. |

Peak RSS was 2.0–2.2 GB. macOS reports a peak memory footprint of 7.0 GB, which includes the Metal buffers that PyTorch (MPS) and MLX allocate in unified memory. Diarization takes about 90% of a cold run.

The same machine on an open recording anyone can rerun: DataHive call `ru_000019` from the benchmark (`live-dev-10`, 19.4 minutes, stereo mixed to mono).

| Run | Time | Peak RSS | Peak footprint |
|---|---|---|---|
| gigaamx, first run with an empty cache | 59.4 s (59.3, 59.4, 59.7), 19.6× real time | 2.2 GB | 6.5 GB |
| gigaamx, re-run with `-n 3` or `--backchannels drop` | 0.19 s | 0.27 GB | 0.26 GB |
| gigastt 2.23.0, one diarization request to a running server | 34.0 s | not measured | not measured |

The gigastt time excludes loading its models, while the gigaamx cold run includes it.

## Limitations

- Apple Silicon and macOS 14 or later only, since recognition goes through MLX. Intel Macs and Linux are not supported. All numbers above come from one M4 Pro, and the tool has not been tried on 8 GB machines.
- The benchmark has no human-labeled conversation yet. The synthetic dialogues are read sentences in random order, so they test turn-taking and voices but not real conversational speech. The real calls have automatic references. Both biases are described in [docs/report.md](docs/report.md#threats-to-validity).
- The real-call references are built channel by channel, which is how `--stereo-split` works too. Stereo mode is therefore close to the reference by construction on that set; the synthetic stereo calls are the fair test.
- The phantom threshold of 0.60 was chosen on dev. Cross-validation there preferred 0.50 by 0.04 points of cpWER, which is within noise. 0.60 was kept because a quiet real participant in an earlier meeting scored 0.57 against another speaker, and merging a real person costs more than keeping a phantom.
- The voice-profile threshold of 0.70 was checked on Common Voice speakers, whose clips are short read sentences. Two recordings of the same person in different rooms or on different microphones may score lower.
- Overlapping speech is not transcribed as two voices. Each word goes to one speaker, and the JSON flags such words with `overlap`.
- Mixed Russian and English speech: the [GigaAM v4 MLX model card](https://hf.co/aystream/GigaAM-v4-e2e-rnnt-mlx) lists Russian–English code-switching, but `v4_rnnt` is not the default here. On the reference recording it agreed with v3 on 88% of words and fixed some misheard Russian words. It also wrote English terms such as PDF or email in Cyrillic or dropped them, and returned one «угу» as "Mm-hmm.", which the backchannel filter does not recognize.
- `pyannote-audio` is pinned to 4.2.x because the cached diarization repeats the internals of `SpeakerDiarization.apply` in that version. Run the golden test before upgrading. `gigaam-mlx` is pinned to a commit for the same reason.

## Related work

- [pyannote.audio](https://github.com/pyannote/pyannote-audio) provides the diarization used here. The [3.1 pipeline card](https://hf.co/pyannote/speaker-diarization-3.1) reports DER on English and multilingual sets such as AMI, DIHARD 3 and VoxConverse, but no Russian evaluation. gigaamx caches its segmentation and embeddings and reproduces its clustering exactly.
- [WhisperX](https://github.com/m-bain/whisperX) (Bain et al., [Interspeech 2023](https://arxiv.org/abs/2303.00747)) combines Whisper, wav2vec2 alignment and pyannote, and gives each word the speaker with the largest time overlap. That rule is the naive baseline in the tables above.
- [whisper-diarization](https://github.com/MahmoudAshraf97/whisper-diarization) uses Whisper with NeMo speaker models and realigns speaker labels to sentence boundaries. gigaamx's "words back to sentence owner" step follows the same idea, and on synthetic dialogues it lowered cpWER.
- [gigastt](https://github.com/ekhodzitsky/gigastt) is a Rust CLI and server that runs GigaAM v3 through ONNX Runtime, with optional WeSpeaker-based diarization. It is the second baseline above.
- [DiarizationLM](https://arxiv.org/abs/2401.03506) (Wang et al., Interspeech 2024) corrects speaker labels with a language model and transfers them back to the original words. The paper reports gains for a fine-tuned PaLM 2 on English telephone speech and losses for zero-shot use. Our zero-shot runs on Russian agree with the second finding. The authors' fine-tuned multilingual Gemma 4 E4B model, run locally, improved cpWER on dev and was on par with no relabelling on test.
- Russian diarization benchmarks: [konon4/asr-diarization-benchmark](https://github.com/konon4/asr-diarization-benchmark) scores private recordings against labels from a commercial ASR service. The [Soniqo diarization benchmark](https://soniqo.audio/ru/benchmarks/diarization) includes 12 synthetic Russian files. We found no open Russian conversational set with human labels.

## Licenses

The gigaamx code is [MIT](LICENSE). The model weights are downloaded separately, and each has its own license:

| Model | License |
|---|---|
| [GigaAM v3/v4](https://github.com/salute-developers/GigaAM) (SaluteDevices), [MLX ports](https://hf.co/aystream) | MIT |
| [pyannote speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1), [segmentation-3.0](https://hf.co/pyannote/segmentation-3.0) | MIT, gated: you accept the terms on Hugging Face |
| [WeSpeaker ResNet34-LM](https://hf.co/pyannote/wespeaker-voxceleb-resnet34-LM) | CC BY 4.0 |

Benchmark data is downloaded by `bench build` and not redistributed here. Common Voice 17.0 Russian is released under CC0 1.0; `bench build` takes it from the unofficial Hugging Face mirror [fixie-ai/common_voice_17_0](https://huggingface.co/datasets/fixie-ai/common_voice_17_0) at a pinned revision, because Mozilla now distributes the dataset only through Mozilla Data Collective after sign-in. The DataHive Russian conversations are CC BY 4.0.

## Development

```bash
uv sync
uv run pytest                                    # synthetic timelines, no models needed
uv run ruff check && uv run ruff format --check
GIGAAMX_GOLDEN=recording.m4a uv run pytest tests/test_golden_pyannote.py
```
