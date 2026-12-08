"""Локальная LLM через mlx-lm (pip install "gigaamx[llm]"): имена говорящих и правка меток по тексту.

1. Имена. Модель читает диалог и предлагает, как зовут говорящих, по обращениям («Борис, что
   скажешь?» → имя того, кто ответил) и представлениям («меня зовут Анна»). Каждое предложение
   сопровождается дословной цитатой. Цитата проверяется: она должна быть в тексте, имя — в цитате.
   Имя применяется только после подтверждения пользователем.
2. Правка меток в духе DiarizationLM (Wang et al., 2024) без дообучения: модель получает кусок
   диалога в виде «<spk:1> слова <spk:2> слова» и возвращает его с исправленными метками; метки
   переносятся на исходные слова выравниванием (TPST), поэтому текст не меняется. По умолчанию
   выключено: включается, только если улучшает cpWER на test (см. docs/report.md).

Только локальные модели: веса лежат в <models>/llm/<имя>, сеть нужна один раз для скачивания.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .types import Utterance, Word

# Выбор по эталону имён и памяти (docs/report.md, раздел «Локальная LLM»).
DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
NAME_RE = re.compile(r"^[А-ЯЁA-Z][а-яёa-z]+(?:-[А-ЯЁA-Z][а-яёa-z]+)?$")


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
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(0.0))


# ---------- имена ----------


@dataclass
class NameSuggestion:
    speaker: str
    name: str
    quote: str
    quote_speaker: str  # кто произнёс цитату
    start: float  # время реплики с цитатой

    def to_dict(self) -> dict:
        return dict(self.__dict__)


NAMES_SYSTEM = (
    "Ты помогаешь подписать расшифровку разговора. Говорящие обозначены «Спикер N». "
    "Найди, как зовут говорящих, только по прямым свидетельствам в тексте: обращение по имени "
    "(тогда имя принадлежит тому, к кому обращаются, обычно он отвечает следующим) или представление "
    "(«меня зовут…», «это Анна»). Не угадывай. Ответь только JSON-массивом объектов "
    '{"speaker": "Спикер N", "name": "Имя", "quote": "дословная цитата из текста с именем"}. '
    "Если свидетельств нет — пустой массив []."
)


def dialogue_lines(utterances: list[Utterance]) -> list[str]:
    return [f"[{u.start:.0f}] {u.speaker}: {u.spoken_text}" for u in utterances if u.spoken_text]


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower().replace("ё", "е")).strip()


def _parse_json_list(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def check_suggestions(raw: list[dict], utterances: list[Utterance]) -> list[NameSuggestion]:
    """Оставляет предложения с проверяемой цитатой: она есть в репликах, имя есть в цитате,
    говорящий существует; одно имя на говорящего (первое по времени)."""
    speakers = {u.speaker for u in utterances}
    out: dict[str, NameSuggestion] = {}
    for d in raw:
        spk, name, quote = str(d.get("speaker", "")), str(d.get("name", "")).strip(), str(d.get("quote", ""))
        if spk not in speakers or not NAME_RE.match(name) or len(_norm(quote)) < 3:
            continue
        if _norm(name) not in _norm(quote).split():
            continue
        where = next((u for u in utterances if _norm(quote) in _norm(u.spoken_text)), None)
        if where is None:
            continue
        if where.speaker == spk and not re.search(r"зовут|меня|это\s", _norm(quote)):
            continue  # к себе по имени не обращаются: так модель путает адресата
        if spk not in out and name not in {s.name for s in out.values()}:
            out[spk] = NameSuggestion(spk, name, quote.strip(), where.speaker, round(where.start, 1))
    return sorted(out.values(), key=lambda s: s.start)


def suggest_names(llm: LocalLLM, utterances: list[Utterance], max_chars: int = 9000) -> list[NameSuggestion]:
    lines = dialogue_lines(utterances)
    raw: list[dict] = []
    chunk: list[str] = []
    for line in [*lines, None]:
        if line is not None and sum(len(x) + 1 for x in chunk) + len(line) < max_chars:
            chunk.append(line)
            continue
        if chunk:
            raw += _parse_json_list(llm.chat(NAMES_SYSTEM, "\n".join(chunk), max_tokens=400))
        chunk = [line] if line is not None else []
    return check_suggestions(raw, utterances)


VOCATIVE = re.compile(r"^\s*([А-ЯЁ][а-яё]+)\s*[,!?]")
INTRO = re.compile(r"(?:меня зовут|это)\s+([А-ЯЁ][а-яё]+)")
NOT_NAMES = {
    "Да", "Нет", "Ну", "Так", "Вот", "Ладно", "Хорошо", "Слушай", "Слушайте", "Смотри", "Смотрите", "Привет",
    "Здравствуйте", "Спасибо", "Пожалуйста", "Короче", "Ага", "Угу", "Окей", "Ок", "Понятно", "Ясно", "Кстати",
    "Подожди", "Погоди", "Извини", "Извините", "Честно", "Конечно", "Блин", "Господи", "Боже", "Мам", "Пап",
    "Ребята", "Коллеги", "Друзья", "Слышишь", "Алло", "Алё", "Всё", "Все", "Тоже", "Значит", "Типа", "Просто",
}  # fmt: skip


def regex_names(utterances: list[Utterance]) -> list[NameSuggestion]:
    """Базовая линия без LLM: «Имя, …» в начале реплики → имя следующего говорящего; «меня зовут Имя»."""
    raw = []
    for i, u in enumerate(utterances):
        text = u.spoken_text
        m = VOCATIVE.match(text)
        if m and m.group(1) not in NOT_NAMES:
            nxt = next((v for v in utterances[i + 1 :] if v.speaker != u.speaker), None)
            if nxt is not None:
                raw.append({"speaker": nxt.speaker, "name": m.group(1), "quote": text[: m.end()].strip()})
        m = INTRO.search(text)
        if m and m.group(1) not in NOT_NAMES:
            raw.append({"speaker": u.speaker, "name": m.group(1), "quote": m.group(0)})
    return check_suggestions(raw, utterances)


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


def relabel(llm: LocalLLM, words: list[Word], chunk_words: int = 80) -> int:
    """Меняет говорящих у слов на месте; возвращает число изменённых слов."""
    speakers = sorted({w.speaker for w in words if w.speaker is not None})
    if len(speakers) < 2:
        return 0
    ids = {s: i + 1 for i, s in enumerate(speakers)}
    back = {i: s for s, i in ids.items()}
    content = [w for w in words if not w.is_punct and w.speaker is not None]
    changed = 0
    for k in range(0, len(content), chunk_words):
        part = content[k : k + chunk_words]
        if len({w.speaker for w in part}) < 2:
            continue
        reply = llm.chat(RELABEL_SYSTEM, compact(part, ids), max_tokens=4 * len(part) + 64)
        labels = transfer([w.text for w in part], parse_compact(reply))
        for w, lab in zip(part, labels, strict=True):
            if lab in back and back[lab] != w.speaker:
                w.speaker = back[lab]
                changed += 1
    return changed
