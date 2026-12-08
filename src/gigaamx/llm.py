"""LLM для экспериментов эталона (pip install "gigaamx[llm]" для локальной mlx-lm): имена и правка меток.

В продукт не входит: на dev-части эталона ни одна из проверенных моделей не дала прироста (docs/report.md).
1. Имена. Модель находит обращения и представления с цитатой; кому принадлежит имя, решает
   gigaamx.names.resolve_names — то же правило, что у поиска имён без LLM.
2. Правка меток в духе DiarizationLM (Wang et al., 2024) без дообучения: кусок диалога в виде
   «<spk:1> слова <spk:2> слова» → исправленные метки, перенос на исходные слова выравниванием (TPST).
   Ухудшает cpWER на dev, поэтому только в эталоне.
Объект llm — LocalLLM (веса в <models>/llm/<имя>) или облачный bench.cloud_llm.CloudLLM: нужен метод chat().
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .names import NameSuggestion, resolve_names
from .types import Utterance, Word

# лучшая из локальных кандидатов на dev (bench/results/study-names-local.json)
DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


def model_dir(models_dir: Path, repo: str = DEFAULT_MODEL) -> Path:
    return Path(models_dir) / "llm" / repo.split("/")[-1]


def download(models_dir: Path, repo: str = DEFAULT_MODEL) -> Path:
    import os

    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_OFFLINE"] = "0"
    dst = model_dir(models_dir, repo)
    snapshot_download(repo, local_dir=dst, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    return dst


class LocalLLM:
    def __init__(self, path: Path | str):
        try:
            from mlx_lm import load
        except ImportError as e:
            raise RuntimeError('Нужен mlx-lm: uv tool install "gigaamx[llm]" (или uv sync --extra llm)') from e
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Нет весов LLM в {path}. Скачайте: gigaamx-download --llm")
        self.model, self.tokenizer = load(str(path))

    def chat(self, system: str, user: str, max_tokens: int = 1024) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # enable_thinking=False выключает рассуждения у шаблонов Qwen3; остальные шаблоны его игнорируют
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        out = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(0.0))
        return re.sub(r"<think>.*?(</think>|$)", "", out, flags=re.S).strip()


# ---------- имена ----------


NAMES_SYSTEM = (
    "Ты помогаешь подписать расшифровку разговора. Найди места, где кого-то из участников называют по имени: "
    "обращение к собеседнику («Борис, как дела?», «я не знаю, Вера») или представление («меня зовут Анна», "
    "«это Олег, здравствуйте»). Пропускай имена людей, о которых только рассказывают, и обращения внутри "
    "пересказа чужих слов. Не решай, кто из говорящих кто: только найди места. Ответь только JSON-массивом "
    'объектов {"name": "имя в именительном падеже", "quote": "дословный отрывок из 3–8 слов с именем", '
    '"kind": "обращение" или "представление"}. Если таких мест нет — [].'
)


def dialogue_lines(utterances: list[Utterance]) -> list[str]:
    return [f"[{u.start:.0f}] {u.speaker}: {u.spoken_text}" for u in utterances if u.spoken_text]


def _parse_json_list(text: str) -> list[dict]:
    """Объекты из ответа модели по одному: ответ, обрезанный лимитом токенов, не теряет найденного."""
    out = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower().replace("ё", "е")).strip()


def suggest_names(llm: LocalLLM, utterances: list[Utterance], max_chars: int = 9000) -> list[NameSuggestion]:
    lines = dialogue_lines(utterances)
    evidence: list[dict] = []
    chunk: list[str] = []
    for line in [*lines, None]:
        if line is not None and sum(len(x) + 1 for x in chunk) + len(line) < max_chars:
            chunk.append(line)
            continue
        if chunk:
            evidence += _parse_json_list(llm.chat(NAMES_SYSTEM, "\n".join(chunk), max_tokens=800))
        chunk = [line] if line is not None else []
    return resolve_names(evidence, utterances)


# ---------- правка меток по тексту (DiarizationLM, без дообучения) ----------

RELABEL_SYSTEM = (
    "Ниже кусок расшифровки разговора. Метка <spk:N> стоит перед словами говорящего N. "
    "Распознавание говорящих иногда ошибается на границах реплик: слово или конец фразы приписаны "
    "соседу. Исправь только метки. Слова не меняй, не добавляй и не удаляй, порядок сохрани. "
    "Используй только уже встречающиеся номера. Ответь только исправленным текстом в том же формате."
)


def compact(words: list[Word], ids: dict[str, int]) -> str:
    out, prev = [], None
    for w in words:
        if w.speaker != prev:
            out.append(f"<spk:{ids[w.speaker]}>")
            prev = w.speaker
        out.append(w.text.strip())
    return " ".join(out)


def parse_compact(text: str) -> list[tuple[str, int]]:
    """«<spk:1> а б <spk:2> в» → [(а, 1), (б, 1), (в, 2)]."""
    out, cur = [], None
    for tok in re.findall(r"<spk:(\d+)>|(\S+)", text):
        if tok[0]:
            cur = int(tok[0])
        elif cur is not None:
            out.append((tok[1], cur))
    return out


def transfer(src: list[str], hyp: list[tuple[str, int]]) -> list[int | None]:
    """TPST: выравнивание слов ответа с исходными (Левенштейн по нормализованным словам);
    исходное слово получает метку совпавшего слова ответа, несовпавшие — None (метка не меняется)."""
    a = [_norm(w) for w in src]
    b = [_norm(w) for w, _ in hyp]
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    out: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        if dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] == b[j - 1]:
                out[i - 1] = hyp[j - 1][1]
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def _match_labels(original: list[str], proposed: list[int | None]) -> dict[int, str]:
    """Номера говорящих в ответе модели → исходные метки по наибольшему совпадению слов.

    Модель вправе перенумеровать говорящих в куске (кто заговорил первым — «1»), поэтому номера ответа
    сопоставляются с исходными метками жадно по числу общих слов, как в DiarizationLM."""
    agree = Counter((lab, spk) for spk, lab in zip(original, proposed, strict=True) if lab is not None)
    out: dict[int, str] = {}
    for (lab, spk), _ in agree.most_common():
        if lab not in out and spk not in out.values():
            out[lab] = spk
    return out


def relabel(llm: LocalLLM, words: list[Word], chunk_words: int = 80) -> int:
    """Меняет говорящих у слов на месте; возвращает число изменённых слов.

    Куски по chunk_words слов; в каждом говорящие нумеруются по порядку появления (как в DiarizationLM),
    ответ переносится на исходные слова выравниванием (TPST) и сопоставлением номеров (_match_labels)."""
    content = [w for w in words if not w.is_punct and w.speaker is not None]
    changed = 0
    for k in range(0, len(content), chunk_words):
        part = content[k : k + chunk_words]
        order = list(dict.fromkeys(w.speaker for w in part))
        if len(order) < 2:
            continue
        ids = {s: i + 1 for i, s in enumerate(order)}
        reply = llm.chat(RELABEL_SYSTEM, compact(part, ids), max_tokens=4 * len(part) + 64)
        labels = transfer([w.text for w in part], parse_compact(reply))
        back = _match_labels([w.speaker for w in part], labels)
        for w, lab in zip(part, labels, strict=True):
            new = back.get(lab) if lab is not None else None
            if new is not None and new != w.speaker:
                w.speaker = new
                changed += 1
    return changed
