# Локальный запуск

Требуются Python 3.12, FFmpeg, FFprobe и запущенный локальный OpenAI-совместимый рантайм с Gemma 4 E4B Q4. Рантайм должен поддерживать `input_audio`, `image_url` и формат ответа `json_schema` в `/v1/chat/completions`. Для GGUF нужно загрузить совместимый мультимодальный проектор. [Веса Unsloth](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF), [мультимодальный режим llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)

## Подготовка окружений

Выполни команды из корня репозитория в PowerShell с установленным `uv`. Два окружения разделяют зависимости сервиса и Open WebUI.

```powershell
uv venv --python 3.12 .venv-transcriber
uv venv --python 3.12 .venv-webui
uv pip install --python .venv-transcriber\Scripts\python.exe -r requirements.txt
uv pip install --python .venv-webui\Scripts\python.exe -r requirements-webui.txt
```

Для проверенного варианта с Unsloth GGUF запусти `llama-server` с моделью `UD-Q4_K_XL` и проектором `mmproj-F16.gguf` из того же набора. Замени пути на свои и оставь терминал открытым.

```powershell
llama-server -m 'путь-к-модели-UD-Q4_K_XL.gguf' --mmproj 'путь-к-mmproj-F16.gguf' --host 127.0.0.1 --port 8081 --ctx-size 8192 --parallel 1 --alias gemma-4-e4b-q4
```

Проверь каталог моделей командой `Invoke-RestMethod http://127.0.0.1:8081/v1/models`. Для этого примера используй `GEMMA_BASE_URL=http://127.0.0.1:8081/v1` и `GEMMA_MODEL=gemma-4-e4b-q4`. Если рантайм требует ключ, передай его в заголовке `Authorization: Bearer …` и укажи сервису `GEMMA_API_KEY_FILE`.

## Сервис обработки

1. Скачай и распакуй [модель сегментации pyannote 3.0](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2). Скачай [модель голосовых эмбеддингов 3D-Speaker](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx).
2. Задай переменные среды из таблицы через `$env:ИМЯ = 'значение'`. Для общего секрета сгенерируй случайное значение командой `& .\.venv-transcriber\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"`.
3. Из корня репозитория запусти сервис в отдельном терминале.

```powershell
& .\.venv-transcriber\Scripts\python.exe -m uvicorn local_transcriber.api:app --app-dir src --host 127.0.0.1 --port 8765
```

| Переменная | Значение |
| --- | --- |
| `GEMMA_BASE_URL` | Базовый URL локального рантайма, например `http://127.0.0.1:8081/v1` |
| `GEMMA_MODEL` | Идентификатор модели из `GET /v1/models` |
| `GEMMA_API_KEY_FILE` | Путь к текстовому файлу с ключом, если рантайм требует авторизацию |
| `DIARIZATION_SEGMENTATION` | Абсолютный путь к `model.onnx` из архива сегментации |
| `DIARIZATION_EMBEDDING` | Абсолютный путь к ONNX-файлу 3D-Speaker |
| `FFMPEG`, `FFPROBE` | Пути к утилитам, если их нет в `PATH` |
| `TRANSCRIBER_TOKEN` | Общий случайный секрет сервиса и Open WebUI для подключения агента и хранения записей. Агент также принимает путь к секрету через `TRANSCRIBER_TOKEN_FILE`. |
| `TRANSCRIBER_DATA_DIR` | Каталог SQLite и исходников незавершённых заданий. Используй постоянный каталог вне репозитория. |
| `SWAGGER_ASSETS_DIR` | Каталог файлов Swagger для работы без сети. В окружении Open WebUI он находится внутри пакета `open_webui/static/swagger-ui`. |

## Open WebUI

1. В новом терминале задай прежний `TRANSCRIBER_TOKEN`, отдельный каталог `DATA_DIR` и случайный `WEBUI_SECRET_KEY` для подписи сессий. Оставь аутентификацию включённой. Для автономного запуска задай `OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`, `ENABLE_OLLAMA_API=false`, `ENABLE_OPENAI_API=true`, `BYPASS_EMBEDDING_AND_RETRIEVAL=true` и `RAG_FILE_MAX_SIZE=200`.
2. Из корня репозитория запусти отдельный экземпляр Open WebUI. Эта точка входа сохраняет вложения без предварительной обработки. Если сервис работает на другом локальном порту, сначала задай `TRANSCRIBER_URL`.

   ```powershell
   & .\.venv-webui\Scripts\python.exe -m uvicorn integrations.openwebui.app:app --app-dir src --host 127.0.0.1 --port 8080 --loop none
   ```

3. Открой [Open WebUI](http://127.0.0.1:8080), создай учётную запись администратора и добавь подключение OpenAI с базовым URL `http://127.0.0.1:8080/agent/v1` и ключом `TRANSCRIBER_TOKEN`. Если уже установлена функция `local_transcriber`, выключи её перед переключением. Для подключения задай следующие пользовательские заголовки.

   ```json
   {
     "X-Agent-User": "{{USER_ID}}",
     "X-Agent-Chat": "{{CHAT_ID}}",
     "X-Agent-Turn": "{{USER_MESSAGE_ID}}",
     "X-Agent-Response": "{{MESSAGE_ID}}",
     "X-Agent-Task": "{{TASK}}"
   }
   ```

   Для запуска из конфигурации окружения задай тот же адрес в `OPENAI_API_BASE_URLS`, секрет в `OPENAI_API_KEYS` и передай в `OPENAI_API_CONFIGS` объект вида `{"0":{"headers":{...}}}`. В отдельном экземпляре `ENABLE_PERSISTENT_CONFIG=false` позволяет брать подключения из окружения при каждом запуске.

4. Выбери «Локальный транскрибатор» в сохранённом чате и прикрепи один файл. Для отдельного экземпляра можно отключить генерацию названий, тегов и дополнительных вопросов через `ENABLE_TITLE_GENERATION=false`, `ENABLE_TAGS_GENERATION=false` и `ENABLE_FOLLOW_UP_GENERATION=false`. Для долгой обработки установи `AIOHTTP_CLIENT_TIMEOUT=1800`. [Подключения Open WebUI](https://docs.openwebui.com/getting-started/quick-start/)

## Swagger

Открой [Swagger UI](http://127.0.0.1:8765/docs), выбери `POST /transcribe`, нажми **Try it out**, прикрепи файл и выбери `json`, `md` или `srt` в параметре `format`. Markdown содержит название, длительность и отчёт. SRT содержит реплики с таймкодами. Этот запрос не создаёт запись в чате.

Принимаются WAV, MP3, M4A, MP4 и MKV до 200 МиБ и 2 часов. Для видео агент выборочно анализирует кадры. Короткие события между кадрами могут отсутствовать в резюме. Исходный файл остаётся в хранилище вложений Open WebUI, а промежуточные данные сервиса очищаются после обработки.

В сохранённом чате можно задавать вопросы по записи обычным текстом. Команда `/записи` показывает ID. Если записей несколько, используй `/вопрос ID | вопрос`.

- `/фрагменты ID` — показать ID фрагментов.
- `/правка ID s… | новый текст` — исправить реплику.
- `/спикер ID 2 | Имя` — переименовать спикера.
- `/экспорт ID md` и `/экспорт ID srt` — получить ссылку на скачивание, действующую 15 минут.
- `/отмена ID` и `/продолжить ID` — управлять заданием. Для отмены во время обработки отправь команду параллельным запросом в том же чате. После перезапуска сервиса приостановленное задание можно продолжить обычным сообщением.
- `/удалить ID` — удалить сохранённый результат и промежуточный исходник, если он ещё есть. Вложение Open WebUI удаляется отдельно в интерфейсе.

## Проверка запуска

```powershell
Invoke-RestMethod http://127.0.0.1:8765/health
Invoke-RestMethod http://127.0.0.1:8080/health
```

Загрузи короткую запись в сохранённый чат, проверь метки реплик, скачай Markdown и SRT и задай вопрос по содержанию. Сервис рассчитан на один процесс Uvicorn и обрабатывает записи по одной. Диаризация длинной записи может задержать другие запросы к FastAPI.

Запускай сервисы на loopback, как в примерах. Прямой маршрут `/transcribe` предназначен для локального использования и доступен без учётной записи Open WebUI. Общий секрет, ключи и каталоги с записями храни вне репозитория.
