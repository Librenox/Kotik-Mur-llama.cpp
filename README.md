# Kotik Mur — llama.cpp patch и GGUF-модели

Патч для [llama.cpp](https://github.com/ggml-org/llama.cpp) с поддержкой собственной архитектуры **`mur`** (модели **Котик Мур** от **Librenox**) + GGUF-экспорт и тестовые GGUF-модели.

## Что внутри

| Файл | Описание |
|---|---|
| `llama.cpp-mur.patch` | Унифицированный патч для llama.cpp (база: версия 1.1.1, коммит `b22c7816a`, декабрь 2026). Добавляет `LLM_ARCH_MUR`, GGUF-ключи/тензоры `mur.*`, загрузчик и граф `src/models/mur.cpp` (GLA-слои `LinearRecurrent`, FullAttention GQA+RoPE+QK-norm, n-gram PLE, tied embeddings). Также включает Android-фиксы (`memalign`, `__ANDROID__`) и опциональный экспериментальный MoE-MRI (`LLAMA_MOE_MRI=1`). |
| `MUR_ARCH.md` | Спецификация архитектуры и GGUF-ключей/тензоров `mur`. |
| `convert_mur_to_gguf.py` | Экспорт `.mur` (MurPack) → GGUF. |
| `convert_mur_pt_to_gguf.py` | Экспорт PyTorch-чекпоинта Mur → GGUF. |

## Применение патча

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b22c7816a   # или применить с fuzz: patch -p1
git apply /path/to/llama.cpp-mur.patch
cmake -B build && cmake --build build -j
./build/bin/llama-cli -m models/mur-150m-q4_k_m.gguf -p "Привет" -n 64
```

## GGUF-модели

Лежат в разделе **Releases** этого репозитория (файлы больше 100 МБ, поэтому не в git-дереве):

- `mur-150m-q4_k_m.gguf` (~116 МБ) — лёгкая Mur-150M q4_k_m для телефона/CPU;
- `mur-150m-f16.gguf` (~302 МБ) — Mur-150M fp16;
- `mur-1b-step26129-f16.gguf` (~1,93 ГиБ) — Mur-1B fp16 (шаг 26129).

Модели — по лицензии **Kotik Mur Model License K1** (см. репозиторий [Librenox/Kotik-Mur](https://github.com/Librenox/Kotik-Mur)).
Патч и скрипты — MIT (Librenox); llama.cpp — MIT (ggml-org).

## Ссылки

- Архитектура, модели, обучение, лицензия: [Librenox/Kotik-Mur](https://github.com/Librenox/Kotik-Mur)
- Движок и приложения: [Librenox/Yingmao](https://github.com/Librenox/Yingmao), [Librenox/Yingmao-Mobile](https://github.com/Librenox/Yingmao-Mobile)

## Поддержать проект

Если вам понравился проект и он оказался полезным — поставьте ⭐ звёздочку этому репозиторию. Это помогает другим найти Librenox и мотивирует развивать проект дальше.

## Замеры и документация

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — условия и результаты замеров (CPU, наш `mur-cli`);
- [docs/assets/speed.png](docs/assets/speed.png) — график скорости генерации GGUF (1600×700, matplotlib).

Коротко (CPU Intel i3-12100F, 6 потоков, Linux): Mur-150M f16 — **133 ток/с**, Mur-150M Q4_K_M — **282 ток/с**;
плотная Mur-Mini 3M (GGUF f16, 5,6 МБ, полное внимание, ctx 2048) — **~3 100 ток/с**.
Замеров обучения через llama.cpp нет — н/д. Устаревший `mur-1b-step26129-f16.gguf` не грузится
(не совпала форма тензоров) — переконвертируйте актуальный чекпоинт Mur-1B.
