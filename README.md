# RAG для mcp-core

Модуль индексирует локальные файлы и публикует три синхронных инструмента через манифест v1. SQLite хранит исходники, версии, материалы и отчёты. Qdrant и локальные процессы llama.cpp выполняют векторный поиск и реранкинг.

| Инструмент | Полномочие | Пример аргументов |
|---|---|---|
| `rag_index` | `rag.index` | `{"file":"notes/example.md"}` |
| `rag_search` | `rag.read` | `{"query":"Как настроить резервное копирование?","limit":5}` |
| `rag_get` | `rag.read` | `{"id":"<id из matches>","view":"metadata"}` |

Путь в `rag_index` отсчитывается от `source_root`. Для чтения байтов материала передайте в `rag_get` его `id`, `view="content"` и `representation_id` из метаданных. Ответ содержит `data_base64` и `next_offset` для следующей части. При наличии обоих полномочий `rag_index` также возвращает ссылку на отчёт.

## Установка в готовый сервер

Целевая среда — Debian 13 amd64, Python 3.13 и окружение готового `mcp-core`. Понадобятся Qdrant с API-ключом, комплект весов и бинарников llama.cpp с `artifacts.lock.json`, модели извлечения, Tesseract и LibreOffice с UNO и Bubblewrap. Установите wheel модуля в то же окружение, что и сервер. Пример использует wheelhouse зависимостей RAG для этой платформы, включая грамматику QML.

```bash
MCP_VENV=/opt/mcp/venv
RAG_BUNDLE=/opt/rag-offline-kit
"$MCP_VENV/bin/python" -m pip install --no-index --find-links "$RAG_BUNDLE/wheelhouse" \
  ./dist/mcp_rag_tool-0.1.1-py3-none-any.whl
"$MCP_VENV/bin/python" -m pip check
```

Для сборки из исходников выполните `python3.13 -m pip wheel --no-deps --wheel-dir dist .` в корне проекта. При офлайн-сборке предварительно установите setuptools ≥77 и используйте `--no-build-isolation --no-index`.

## Настройка

Wheel устанавливает `rag.toml`, `mcp.toml` и `rag-module.json` в `$MCP_VENV/share/mcp/rag/`. Скопируйте `rag.toml` и манифест в каталог конфигурации экземпляра. В `rag.toml` укажите действующий `mcp_config`, абсолютные пути корпуса и служб, адреса Qdrant и четырёх ролей llama.cpp, профиль, число потоков, параметры извлечения и лимиты. Файл ключа Qdrant должен принадлежать сервисному пользователю и иметь режим `0600`. Для состояния и записей запуска создайте каталоги с режимом `0700`. Служебные файлы храните вне корпуса. Модуль принимает числовые loopback-адреса IPv4 и IPv6. [Профиль RAG](rag.toml)

В действующем TOML ядра добавьте нужные полномочия в верхнеуровневый массив `grants` и подключите манифест. Сохраните имеющиеся модули и ограничения экземпляра. Путь к манифесту разрешается относительно TOML ядра.

```toml
[[modules]]
manifest = "rag-module.json"
```

Хост, порт, путь MCP и лимиты диспетчера задаются в `[server]` и `[execution]` ядра. Для импорта с дедлайном 900 секунд поставляемый пример отводит диспетчеру 960 секунд, включая запуск обработчика. Для нового экземпляра можно взять пример целиком. [Профиль MCP](mcp.toml) · [Руководство по внешним инструментам](specs/add-external-tool.md)

## Запуск и проверка

Запустите локальный Qdrant с адресом и ключом из профиля RAG. Выполните команды от сервисного пользователя. Укажите абсолютный путь `MCP_RAG_CONFIG` также в окружении службы `mcp-core`, чтобы его унаследовали обработчики.

```bash
export MCP_RAG_CONFIG=/etc/mcp/rag.toml
"$MCP_VENV/bin/mcp-rag-check" launch
"$MCP_VENV/bin/mcp-rag-check" preflight
"$MCP_VENV/bin/mcp-rag-admin" init
"$MCP_VENV/bin/mcp-core" --config /etc/mcp/mcp.toml
```

Для уже запущенной службы примените конфигурацию её обычным перезапуском. Подключитесь к `mcp_url` из stdout по Streamable HTTP. Проверьте `tools/list`, проиндексируйте документ, найдите его через `rag_search` и передайте полученный ID в `rag_get`. Сохранённые материалы можно читать по ID после остановки Qdrant и моделей.

Команда `mcp-rag-check stop` останавливает модельные процессы настроенного профиля. Для нагрузочной приёмки подготовьте отдельный корпус и состояние. Команда `mcp-rag-check acceptance` добавляет контрольные документы в этот корпус, берёт пути из `[acceptance]` и пишет результат в `report`. При фиксированном порте она строит URL из TOML ядра. При порте `0` задайте опубликованный URL в `acceptance.mcp_url`. [Подробная приёмка](specs/002-add-rag-module/quickstart.md) · [Контракт операций](specs/002-add-rag-module/contracts/rag-tools.md)
