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
from dataclasses import dataclass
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

    def complete(self, user: str, max_tokens: int | None = None) -> str:
        """Запрос дообученной модели DiarizationLM в её формате: один ход пользователя без системного текста.
        Шаблон чата Gemma 4 срезает пробел в конце «--> », а при обучении он был, поэтому запрос собран
        вручную, как в примере авторов (BOS добавляет токенизатор)."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = f"<|turn>user\n{user}<turn|>\n<|turn>model\n"
        n = len(self.tokenizer.encode(prompt))
        out = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens or int(n * 1.2) + 16,
            sampler=make_sampler(0.0),
        )
        return out.strip()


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


@dataclass
class Chunk:
    """Один запрос к модели: индексы слов, запрос, ответ и предложенный говорящий для каждого слова."""

    idx: list[int]
    prompt: str
    reply: str
    proposed: list[str | None]


def content_words(words: list[Word]) -> list[Word]:
    return [w for w in words if not w.is_punct and w.speaker is not None]


def propose_chat(llm, content: list[Word], chunk_words: int = 80, system: str = RELABEL_SYSTEM) -> list[Chunk]:
    """Модель общего назначения без дообучения: куски по chunk_words слов, в каждом говорящие нумеруются
    по порядку появления; ответ переносится на слова (TPST) и номера сопоставляются с исходными метками."""
    out = []
    for k in range(0, len(content), chunk_words):
        part = content[k : k + chunk_words]
        order = list(dict.fromkeys(w.speaker for w in part))
        if len(order) < 2:
            continue
        ids = {s: i + 1 for i, s in enumerate(order)}
        prompt = compact(part, ids)
        reply = llm.chat(system, prompt, max_tokens=4 * len(part) + 64)
        labels = transfer([w.text for w in part], parse_compact(reply))
        back = _match_labels([w.speaker for w in part], labels)
        proposed = [back.get(lab) if lab is not None else None for lab in labels]
        out.append(Chunk(list(range(k, k + len(part))), prompt, reply, proposed))
    return out


ASK_SYSTEM = (
    "Ниже кусок расшифровки разговора. Метка <spk:N> стоит перед словами говорящего N. "
    "Для слов в двойных скобках ⟦…⟧ программа не уверена, кто их сказал. По смыслу разговора реши, "
    "кто из говорящих произнёс слова в скобках. Ответь одним числом — номером говорящего."
)


def doubtful_spans(content: list[Word], threshold: float, max_words: int = 8, bridge: int = 1) -> list[tuple[int, int]]:
    """Участки сомнительных слов (уверенность ниже threshold); соседние участки через bridge слов
    склеиваются, участки длиннее max_words пропускаются: длинные куски оставляем акустике."""
    spans: list[list[int]] = []
    for i, w in enumerate(content):
        if w.confidence is not None and w.confidence < threshold:
            if spans and i - spans[-1][1] <= bridge:
                spans[-1][1] = i + 1
            else:
                spans.append([i, i + 1])
    return [(a, b) for a, b in spans if b - a <= max_words]


def ask_prompt(content: list[Word], a: int, b: int, context: int, ids: dict[str, int]) -> str:
    """Контекст с метками говорящих; у слов в скобках метки нет, после скобок метка ставится заново
    (compact начинает каждый кусок с метки)."""
    left, right = content[max(0, a - context) : a], content[b : b + context]
    span = " ".join(w.text.strip() for w in content[a:b])
    parts = [compact(left, ids)] if left else []
    parts.append(f"⟦{span}⟧")
    if right:
        parts.append(compact(right, ids))
    return " ".join(parts)


def propose_ask(
    llm, content: list[Word], threshold: float, context: int = 40, max_words: int = 8, system: str = ASK_SYSTEM
) -> list[Chunk]:
    """Каскад: акустика выбирает сомнительные участки, модель только отвечает, чей это участок.
    Говорящие нумеруются по порядку появления в окне контекста; ответ — номер одного из них."""
    out = []
    for a, b in doubtful_spans(content, threshold, max_words):
        window = content[max(0, a - context) : b + context]
        order = list(dict.fromkeys(w.speaker for w in window))
        if len(order) < 2:
            continue
        ids = {s: i + 1 for i, s in enumerate(order)}
        prompt = ask_prompt(content, a, b, context, ids)
        reply = llm.chat(system, prompt, max_tokens=8)
        m = re.search(r"\d+", reply)
        n = int(m.group()) if m else 0
        lab = order[n - 1] if 1 <= n <= len(order) else None
        out.append(Chunk(list(range(a, b)), prompt, reply, [lab] * (b - a)))
    return out


# Формат дообученных моделей DiarizationLM (diarizers-community/DiarizationLM-Gemma-4-E4B-v2):
# «<speaker:1> слова <speaker:2> слова --> », ответ в том же виде до « [eod]». Говорящие нумеруются
# по первому появлению на всю запись (не по кускам), куски режутся пополам, пока не станут короче
# DLM_MAX_CHARS. У авторов 4000 символов английского; русский плотнее (~2,9 символа на токен),
# поэтому 2500 — чтобы запрос и ответ уложились в 2560 токенов, на которых модель обучалась.
DLM_MAX_CHARS = 2500
DLM_SUFFIX = " --> "
DLM_END = "[eod]"


def dlm_text(texts: list[str], ids: list[int]) -> str:
    out, prev = [], None
    for t, i in zip(texts, ids, strict=True):
        if i != prev:
            out.append(f"<speaker:{i}>")
            prev = i
        out.append(t)
    return " ".join(out)


def parse_dlm(reply: str) -> list[tuple[str, int]]:
    reply = reply.split(DLM_END)[0]
    out, cur = [], None
    for tok in re.findall(r"<(?:speaker|spk):(\d+)>|(\S+)", reply):
        if tok[0]:
            cur = int(tok[0])
        elif cur is not None:
            out.append((tok[1], cur))
    return out


def dlm_segments(texts: list[str], ids: list[int], start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Как JsonUtteranceReader у авторов: делить пополам, пока текст куска не короче max_chars."""
    if end - start > 1 and len(dlm_text(texts[start:end], ids[start:end])) + len(DLM_SUFFIX) > max_chars:
        mid = (start + end) // 2
        return dlm_segments(texts, ids, start, mid, max_chars) + dlm_segments(texts, ids, mid, end, max_chars)
    return [(start, end)]


def propose_dlm(llm, content: list[Word], max_chars: int = DLM_MAX_CHARS) -> list[Chunk]:
    order = list(dict.fromkeys(w.speaker for w in content))
    if len(order) < 2 or len(order) > 10:  # модели DiarizationLM обучены на номерах 1–10
        return []
    num = {s: i + 1 for i, s in enumerate(order)}
    texts = [w.text.strip() for w in content]
    ids = [num[w.speaker] for w in content]
    out = []
    for a, b in dlm_segments(texts, ids, 0, len(content), max_chars):
        prompt = dlm_text(texts[a:b], ids[a:b]) + DLM_SUFFIX
        reply = llm.complete(prompt)
        labels = transfer(texts[a:b], parse_dlm(reply))
        proposed = [order[lab - 1] if lab is not None and 1 <= lab <= len(order) else None for lab in labels]
        out.append(Chunk(list(range(a, b)), prompt, reply, proposed))
    return out


def locality_gate(before: list[str], after: list[str], max_span: int, min_span: int = 1) -> list[str]:
    """LG-TPST авторов: правка модели принимается только на участке подряд изменённых слов не длиннее
    max_span (стыки реплик, короткие реакции); длинные участки остаются за акустикой."""
    out = list(before)
    i, n = 0, len(before)
    while i < n:
        if after[i] != before[i]:
            j = i
            while j < n and after[j] != before[j]:
                j += 1
            if min_span <= j - i <= max_span:
                out[i:j] = after[i:j]
            i = j
        else:
            i += 1
    return out


def apply_proposals(
    content: list[Word],
    chunks: list[Chunk],
    max_span: int | None = None,
    max_confidence: float | None = None,
    min_span: int = 1,
) -> int:
    """Меняет говорящих на месте; возвращает число изменённых слов. Сначала шлюз по длине участка
    (max_span), затем по акустике: правка принимается, только если уверенность в исходном говорящем
    ниже max_confidence (gigaamx.confidence)."""
    before = [w.speaker for w in content]
    after = list(before)
    for ch in chunks:
        for i, lab in zip(ch.idx, ch.proposed, strict=True):
            if lab is not None:
                after[i] = lab
    if max_span is not None:
        after = locality_gate(before, after, max_span, min_span)
    changed = 0
    for w, b, a in zip(content, before, after, strict=True):
        if a == b:
            continue
        if max_confidence is not None and w.confidence is not None and w.confidence >= max_confidence:
            continue
        w.speaker = a
        changed += 1
    return changed


def relabel(
    llm,
    words: list[Word],
    chunk_words: int = 80,
    method: str = "chat",
    max_span: int | None = None,
    max_confidence: float | None = None,
) -> int:
    """Правка говорящих по тексту. method: chat — модель переписывает метки во всём тексте; ask — модель
    отвечает только про сомнительные участки (каскад); dlm — дообученная модель DiarizationLM."""
    from .confidence import DOUBT

    content = content_words(words)
    if method == "dlm":
        chunks = propose_dlm(llm, content)
    elif method == "ask":
        chunks = propose_ask(llm, content, DOUBT)
    else:
        chunks = propose_chat(llm, content, chunk_words)
    return apply_proposals(content, chunks, max_span, max_confidence)
