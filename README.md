# gigaamx

English · [Русский: офлайн-расшифровка русской речи по говорящим](README.ru.md)

[![CI](https://github.com/dmngwtf/gigaamx/actions/workflows/ci.yml/badge.svg)](https://github.com/dmngwtf/gigaamx/actions/workflows/ci.yml)
![macOS 14+ Apple Silicon](https://img.shields.io/badge/macOS_14%2B-Apple_Silicon-lightgrey)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

gigaamx is offline Russian speech-to-text (ASR) with speaker diarization for Apple Silicon Macs (M1 and later). It runs [GigaAM](https://github.com/salute-developers/GigaAM) through MLX for recognition and [pyannote speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1) to work out who spoke when. It comes as a native macOS app, a CLI and a Python API.

On a MacBook Pro M4 Pro, a 25-minute meeting takes 81 seconds. After that, changing the speaker count, the names or the backchannel mode takes 0.2 seconds, because the expensive stages are cached. Audio never leaves the machine: after a one-time model download of about 930 MB, nothing needs the network.

<p align="center">
  <img src="docs/screenshot.png" width="820" alt="gigaamx macOS app: a Russian meeting transcript split by speaker, with history, speaker shares and re-count settings">
</p>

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

## Install

You need an Apple Silicon Mac with macOS 14 or later (the oldest MLX and PyTorch wheels target 14.0), [Homebrew](https://brew.sh) and a free Hugging Face account.

### macOS app

```bash
brew install ffmpeg uv
xcode-select --install            # Swift compiler for the launcher, if missing
git clone https://github.com/dmngwtf/gigaamx && cd gigaamx
scripts/build_app.sh --dmg        # dist/gigaamx.app and dist/gigaamx-<version>-arm64.dmg
```

The bundle carries its own Python 3.12 with all dependencies and a small Swift launcher that shows the UI in a WKWebView. The .app takes 1.5 GB, the .dmg 667 MB. ffmpeg still comes from Homebrew.

The app is ad-hoc signed and not notarized. A copy you built yourself opens normally. A .dmg copied to another Mac is blocked on first launch: open it once from System Settings → Privacy & Security → Open Anyway.

To transcribe, drop a recording onto the window or the Dock icon, or press ⌘O. Past transcripts stay in the history on the left. In the window you can rename speakers and recount from the cache with another speaker count, recording type, stereo mode or backchannel mode. Clicking a timestamp plays the audio from there, and ⌘F searches the dialogue. Copy puts the TXT on the clipboard; Export saves TXT, MD, SRT or JSON to Downloads.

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

The flags below all recompute from the cache. Run `gigaamx --help` for the full list.

| Flag | Default | Effect |
|---|---|---|
| `-n`, `--min-speakers`, `--max-speakers` | from preset | Exact count or bounds. `-n` turns off phantom merging. |
| `--backchannels compact\|drop\|keep` | `compact` | Short reactions such as «угу» or «да-да» become an inline aside, are removed, or stay as separate turns. `drop` only removes them in the middle of someone else's monologue. |
| `--threshold` | 0.7046 | pyannote 3.1 clustering threshold. A higher value gives fewer speakers. |
| `--phantom-cosine` | 0.65 | Voice similarity needed to merge a phantom into another speaker. |
| `--phantom-share` | 0.10 | Share of speech below which a speaker becomes a phantom candidate. |
| `--no-phantoms` | | Keep every speaker pyannote found. |

Other flags: `--model v3_rnnt|v3_ctc|v4_rnnt|v4_ctc`, `--device mps|cpu` for diarization, `--no-cache` to recompute everything, `--download-models`, `-q`.

## How it works

The pipeline runs five stages. They have the same names as the stages in the report.

1. Prepare (`Подготовка`): ffmpeg decodes the first audio track to 16 kHz mono 16-bit PCM aligned to container timestamps (`aresample=async=1:first_pts=0`).
2. Diarize (`Диаризация`): pyannote segmentation-3.0 and WeSpeaker ResNet34 embeddings run on MPS, and the features are cached. Agglomerative clustering then produces the speaker turns.
3. Clean up (`Очистка`): phantom speakers are merged. Turns shorter than 0.1 s are dropped, and A–B–A flips where B lasts under 0.25 s are smoothed out.
4. Recognize (`Распознавание`): GigaAM VAD cuts speech into 1–20 s chunks, and GigaAM RNNT on MLX returns words with timestamps. Silent chunks are skipped. Chunks denser than 30 characters per second are dropped as hallucinations, and loops of repeated words are collapsed.
5. Align (`Выравнивание`): each word gets the speaker whose turn covers it. A fragment of up to three words that switches speaker mid-sentence goes back to whoever said most of that sentence. Reactions become asides, and overlapping speech is marked.

The cache lives in `~/.cache/gigaamx/<hash>/`, or in `$GIGAAMX_CACHE` if set. The hash is taken from the file content, so renaming a recording keeps its cache and editing the audio resets it. Three things are stored: the decoded WAV, the pyannote features, and the raw GigaAM words before filtering. Everything downstream is recomputed on each run, in under 0.1 s.

While pyannote is still loaded, the first run also clusters the variants you are likely to try next. These are the automatic count, the detected count ±2, and the preset bounds. A new `--threshold` re-clusters from the cached embeddings once and is then cached too. A 25-minute recording uses about 50 MB of cache, mostly the WAV.

### Why not raw GigaAM + pyannote, or WhisperX?

- Stock pyannote recomputes segmentation and embeddings each time you change `num_speakers`. In the run above that is 72 of the 81 seconds. gigaamx caches those features and only re-clusters. `tests/test_golden_pyannote.py` checks that the turns and speaker embeddings match `SpeakerDiarization.apply` from pyannote.audio 4.2.
- pyannote 3.1 can split one person into two. A short fragment like «ага» or «угу» holds too little audio for a stable voice embedding. gigaamx compares each low-share speaker's centroid embedding with the confirmed speakers and merges it at a cosine similarity of 0.65 or more. If a speaker has fewer than three embeddings, the neighbouring turns decide where it goes. Every merge appears in the report with its similarity.
- VBR MP3 and M4A files can decode with slightly different timing in different libraries, and then the diarization turns and the ASR words drift apart. Here, ffmpeg decodes the file once, and both models read the same 16 kHz array.
- WhisperX is built on faster-whisper, whose CTranslate2 backend has no Apple GPU support. On a Mac, recognition runs on the CPU, and word timestamps come from a separate wav2vec2 alignment model. gigaamx runs GigaAM on the GPU through MLX, and GigaAM returns word timestamps itself. pyannote runs on MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`. If an MPS operation still fails, it retries on the CPU and notes this in the report.
- With `--stereo-split`, a call recorded with one person per channel is transcribed channel by channel instead of being diarized as a mix. A word is dropped when its own channel is more than 6 dB quieter than the other channel at the same moment, which means it is the other side's echo. If the channels don't look like a call, gigaamx falls back to diarization and says so.

## Benchmarks

Test setup: MacBook Pro with M4 Pro and 24 GB, macOS 26.5, Python 3.12.15, torch 2.15.0, MLX 0.32.5, pyannote.audio 4.2.0 and gigaam-mlx 0.4.1. The settings were GigaAM v3 RNNT and preset `auto`. The input was a 25.1-minute m4a meeting with three participants. Times are wall-clock times from `/usr/bin/time -l` for the whole command.

| Run | Time | Notes |
|---|---|---|
| First run, empty cache | 81 s | Median of 3 runs (81, 82, 96 s), about 18× real time. Diarization takes 72 s on MPS, recognition 7 s. |
| Re-run with another `-n`, `--names`, `--backchannels`, preset or format | 0.17 s | Every stage comes from the cache. |
| Re-run with a new `--threshold` | 13.7 s, then 0.18 s | Re-clustering from the cached embeddings. |
| Re-run with `--model v4_rnnt` vs `v3_rnnt` | 5.1 s vs 7.0 s | New recognition, diarization from the cache. Peak RSS 1.0 GB vs 1.5 GB. |

Peak RSS was 2.0–2.2 GB. macOS reports a peak memory footprint of 7.0 GB, which includes the Metal buffers that PyTorch (MPS) and MLX allocate in unified memory. Diarization takes about 90% of a cold run.

## Limitations

- Apple Silicon and macOS 14 or later only, since recognition goes through MLX. Intel Macs and Linux are not supported. All numbers above come from one M4 Pro, and the tool has not been tried on 8 GB machines.
- The cleanup thresholds come from one real meeting and synthetic timelines. On that recording the phantom had a similarity of 0.68 to its real speaker, and a quiet real participant had 0.57, so 0.65 sits closer to the phantom: wrongly merging a real person costs more. Your recordings may need `--threshold` or `--phantom-cosine`.
- Stereo mode has been tested only on a synthetic call.
- Overlapping speech is not transcribed as two voices. Each word goes to one speaker, and the JSON flags such words with `overlap`.
- Mixed Russian and English speech: the [GigaAM v4 MLX model card](https://hf.co/aystream/GigaAM-v4-e2e-rnnt-mlx) lists Russian–English code-switching, but `v4_rnnt` is not the default here. On the reference recording it agreed with v3 on 88% of words and fixed some misheard Russian words. It also wrote English terms such as PDF or email in Cyrillic or dropped them, and returned one «угу» as "Mm-hmm.", which the backchannel filter does not recognize. Telling which model is more accurate needs a reference transcript.
- `pyannote-audio` is pinned to 4.2.x because the cached diarization repeats the internals of `SpeakerDiarization.apply` in that version. Run the golden test before upgrading. `gigaam-mlx` is pinned to a commit for the same reason.

## Licenses

The gigaamx code is [MIT](LICENSE). The model weights are downloaded separately, and each has its own license:

| Model | License |
|---|---|
| [GigaAM v3/v4](https://github.com/salute-developers/GigaAM) (SaluteDevices), [MLX ports](https://hf.co/aystream) | MIT |
| [pyannote speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1), [segmentation-3.0](https://hf.co/pyannote/segmentation-3.0) | MIT, gated: you accept the terms on Hugging Face |
| [WeSpeaker ResNet34-LM](https://hf.co/pyannote/wespeaker-voxceleb-resnet34-LM) | CC BY 4.0 |

## Development

```bash
uv sync
uv run pytest                                    # synthetic timelines, no models needed
uv run ruff check && uv run ruff format --check
GIGAAMX_GOLDEN=recording.m4a uv run pytest tests/test_golden_pyannote.py
```
