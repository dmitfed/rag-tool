"""Загрузка доверенной конфигурации офлайн-модуля RAG."""

from dataclasses import dataclass
from ipaddress import ip_address
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
import sys
import tomllib
from urllib.parse import urlsplit

from .extract.office_runtime import OfficeConfig

CONFIG_ENV = "MCP_RAG_CONFIG"
PUBLIC_SEARCH_LIMIT = 20
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


class ConfigurationError(ValueError):
    """Ошибка конфигурации с именем поля без исходного значения."""


@dataclass(frozen=True)
class Limits:
    """Ограничения объёма и времени операций, применяемые по умолчанию."""

    max_source_bytes: int = 64 * 1024 * 1024
    max_pdf_pages: int = 100
    max_unpacked_bytes: int = 256 * 1024 * 1024
    pool_limit: int = 32
    default_min_score: float = 0.0
    index_timeout_seconds: float = 900.0
    search_timeout_seconds: float = 45.0
    get_timeout_seconds: float = 3.0
    startup_timeout_seconds: float = 240.0
    preflight_timeout_seconds: float = 180.0
    office_probe_timeout_seconds: float = 15.0
    acceptance_call_timeout_seconds: float = 960.0


@dataclass(frozen=True)
class QdrantConfig:
    """Локальный REST endpoint Qdrant и путь к отдельному файлу ключа."""

    url: str
    api_key_file: Path


@dataclass(frozen=True)
class InferenceConfig:
    """Локальные endpoints моделей и файлы доверенной конфигурации запуска."""

    embed_url: str
    rerank_url: str
    describe_url: str
    artifact_lock: Path
    runtime_dir: Path
    generator_url: str | None = None

    def generator_endpoint(self, argument: str | None = None, *, required: bool = True) -> str | None:
        supplied = loopback_origin(argument, "inference.generator_url") if argument is not None else None
        return operator_value("inference.generator_url", self.generator_url, supplied, required=required)


@dataclass(frozen=True)
class ExtractConfig:
    """Подготовленные локальные модели, OCR-данные и правила для заголовков C/C++."""

    docling_model_dir: Path
    layout_model_dir: Path
    formula_model_dir: Path
    tessdata_dir: Path
    header_map: tuple[tuple[str, str], ...]
    tesseract: Path = Path("/usr/bin/tesseract")
    ocr_languages: tuple[str, ...] = ("eng", "rus")
    cpu_threads: int = 2
    office: OfficeConfig = OfficeConfig()


@dataclass(frozen=True)
class LaunchConfig:
    """Настройки управляемого запуска четырёх модельных служб."""

    bundle: Path
    profile: str
    threads: int
    gpu: str | None
    gpu_layers: int | None
    context_size: int = 4096


@dataclass(frozen=True)
class AcceptanceConfig:
    """Пути контрольного корпуса, отчёта и при необходимости URL экземпляра."""

    fixtures: Path
    report: Path
    mcp_url: str | None


@dataclass(frozen=True)
class StorageConfig:
    """Данные, необходимые для чтения сохранённого материала по ID."""

    source_root: Path
    state_dir: Path
    diagnostics_path: Path
    limits: Limits


@dataclass(frozen=True)
class RagConfig:
    """Проверенные настройки одного корпуса без содержимого файла ключа."""

    source_root: Path
    state_dir: Path
    diagnostics_path: Path
    qdrant: QdrantConfig
    inference: InferenceConfig
    extract: ExtractConfig
    limits: Limits
    mcp_config: Path | None = None
    launch: LaunchConfig | None = None
    acceptance: AcceptanceConfig | None = None


def loopback_origin(value: object, field: str) -> str:
    """Разрешить только HTTP origin с числовым адресом loopback.

    Каноническая запись IPv6 сохраняет квадратные скобки. Явные учётные
    данные, параметры запроса и пути отклоняются до создания транспорта.
    Числовой адрес устраняет зависимость от DNS и записей hosts.
    """
    if not isinstance(value, str) or any(ord(char) < 33 for char in value) or "?" in value or "#" in value:
        raise ConfigurationError(f"{field}: требуется локальный HTTP origin")
    try:
        parts = urlsplit(value)
        host = ip_address(parts.hostname or "")
        port = parts.port
    except ValueError:
        raise ConfigurationError(f"{field}: недопустимый HTTP origin") from None
    if (parts.scheme != "http" or not host.is_loopback or "%" in parts.netloc
            or parts.username is not None or parts.password is not None or parts.path not in ("", "/")
            or port == 0):
        raise ConfigurationError(f"{field}: требуется локальный HTTP origin")
    address = f"[{host}]" if host.version == 6 else str(host)
    return f"http://{address}:{80 if port is None else port}"


def local_mcp_url(value: object) -> str:
    """Сохранить HTTP-путь экземпляра и проверить локальность origin для приёмки."""
    if not isinstance(value, str) or any(ord(char) < 33 for char in value) or "?" in value or "#" in value:
        raise ConfigurationError("mcp_url: требуется локальный URL с путём MCP")
    try:
        parts = urlsplit(value)
    except ValueError:
        raise ConfigurationError("mcp_url: неверный URL") from None
    if not re.fullmatch(r"/(?:[A-Za-z0-9_.~-]+(?:/[A-Za-z0-9_.~-]+)*)?", parts.path) or (
        {".", ".."} & set(parts.path.split("/"))
    ):
        raise ConfigurationError("mcp_url: недопустимый путь MCP")
    return loopback_origin(f"{parts.scheme}://{parts.netloc}", "mcp_url") + parts.path


def operator_value[T](field: str, configured: T | None, argument: T | None, *, required: bool = True) -> T | None:
    """Поддержать параметры старой CLI, исключив расхождение со значением TOML."""
    if configured is not None and argument is not None and configured != argument:
        raise ConfigurationError(f"{field}: параметр команды расходится с TOML")
    value = configured if configured is not None else argument
    if required and value is None:
        raise ConfigurationError(f"{field}: укажите значение в TOML")
    return value


def local_http_client(origin: str, *, headers: dict[str, str] | None = None):
    """Создать клиент для проверенного origin без прокси и переадресаций.

    Общая точка создания клиента не даёт настройкам окружения направить
    запрос локальных служб на внешний прокси. Дополнительные заголовки
    хранятся только в экземпляре клиента.
    """
    import httpx2

    return httpx2.AsyncClient(
        base_url=loopback_origin(origin, "endpoint"), headers=headers,
        trust_env=False, follow_redirects=False,
    )


def _mapping(value: object, allowed: set[str], section: str) -> dict:
    """Проверить список полей таблицы без вывода неизвестного ввода в ошибку."""
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ConfigurationError(f"{section}: неверные поля конфигурации")
    return value


def _absolute_path(value: object, field: str) -> Path:
    """Принять абсолютный путь оператора и исключить неоднозначные сегменты."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ConfigurationError(f"{field}: требуется абсолютный путь")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ConfigurationError(f"{field}: требуется абсолютный путь")
    return path


def _existing_path(value: object, field: str, *, directory: bool) -> Path:
    """Проверить доступность и тип пути, вернуть его фактическое расположение."""
    path = _absolute_path(value, field)
    try:
        resolved = path.resolve(strict=True)
        metadata = resolved.stat()
        valid = stat.S_ISDIR(metadata.st_mode) if directory else stat.S_ISREG(metadata.st_mode)
    except (OSError, RuntimeError):
        raise ConfigurationError(f"{field}: путь недоступен") from None
    if not valid:
        raise ConfigurationError(f"{field}: тип пути не соответствует назначению")
    return resolved


def _private_runtime(value: object) -> Path:
    """Проверить закрытый каталог запуска или его существующий родитель.

    Лаунчер может создать каталог позднее. Закрытые каталоги и режим
    без символьных ссылок защищают запись запуска между вызовами.
    """
    field = "inference.runtime_dir"
    path = _absolute_path(value, field)
    try:
        existing = path if os.path.lexists(path) else path.parent
        metadata = existing.lstat()
        valid = (
            existing.resolve(strict=True) == existing and stat.S_ISDIR(metadata.st_mode)
            and metadata.st_uid == os.geteuid() and metadata.st_mode & 0o077 == 0
        )
    except (OSError, RuntimeError):
        valid = False
    if not valid:
        raise ConfigurationError(f"{field}: нужен закрытый каталог сервисного пользователя")
    return path


def read_qdrant_key(path: Path) -> str:
    """Прочитать короткий приватный файл ключа через открытый дескриптор.

    Проверка владельца и режима выполняется на том же дескрипторе, из
    которого читается ключ. Значение не входит в исключения и журнал.
    """
    field = "qdrant.api_key_file"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid()
                    or metadata.st_mode & 0o077 or not 0 < metadata.st_size <= 4096):
                raise ConfigurationError(f"{field}: требуется закрытый файл сервисного пользователя")
            raw = stream.read(4097)
    except OSError:
        raise ConfigurationError(f"{field}: файл ключа недоступен") from None
    key = raw.rstrip(b"\r\n")
    if len(raw) > 4096 or not key or any(not 33 <= char <= 126 for char in key):
        raise ConfigurationError(f"{field}: ключ должен быть строкой ASCII")
    return key.decode("ascii")


def load_artifact_lock(path: Path) -> dict:
    """Прочитать ведомость v1 и проверить заголовок и обязательные разделы.

    Содержимое ведомости используется отдельными проверками запуска для
    сопоставления байтов артефактов и эталонов профиля.
    """
    def reject_nonfinite(_: str):
        """Отклонить литералы NaN и бесконечности при декодировании ведомости."""
        raise ValueError("nonfinite JSON")

    try:
        with path.open("rb") as stream:
            data = json.load(stream, parse_constant=reject_nonfinite)
        version = data.get("schema_version") if isinstance(data, dict) else None
        if type(version) is not int or version != 1 or any(
            not isinstance(data.get(field), dict) or not data[field]
            for field in ("artifacts", "embedding_profile", "checks")
        ):
            raise ValueError("bad artifact lock")
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise ConfigurationError("inference.artifact_lock: требуется читаемая ведомость v1") from None
    return data


def _extract_config(table: dict) -> ExtractConfig:
    """Проверить локальные каталоги и упорядоченные шаблоны выбора грамматики."""
    paths = [
        _existing_path(table.get(field), f"extract.{field}", directory=True)
        for field in ("docling_model_dir", "layout_model_dir", "formula_model_dir", "tessdata_dir")
    ]
    header_map = table.get("header_map", {})
    if not isinstance(header_map, dict):
        raise ConfigurationError("extract.header_map: требуется таблица шаблонов")
    for pattern, grammar in header_map.items():
        if (not pattern or len(pattern) > 1024 or "\\" in pattern
                or any(ord(char) < 32 for char in pattern)
                or any(part in ("", ".", "..") for part in pattern.split("/"))
                or grammar not in ("c", "cpp")):
            raise ConfigurationError("extract.header_map: неверный шаблон пути или грамматика")
    languages = table.get("ocr_languages", list(ExtractConfig.ocr_languages))
    if not isinstance(languages, list) or not languages or any(
        not isinstance(item, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", item) for item in languages
    ):
        raise ConfigurationError("extract.ocr_languages: требуются имена языков Tesseract")
    threads = _positive_int(table.get("cpu_threads", ExtractConfig.cpu_threads), "extract.cpu_threads")
    tesseract = _absolute_path(table.get("tesseract", str(ExtractConfig.tesseract)), "extract.tesseract")
    office = _mapping(table.get("office", {}), set(OfficeConfig.__dataclass_fields__), "extract.office")
    binaries = {name: _absolute_path(value, f"extract.office.{name}") for name, value in office.items()}
    return ExtractConfig(*paths, tuple(header_map.items()), tesseract, tuple(languages), threads, OfficeConfig(**binaries))


def _positive_int(value: object, field: str) -> int:
    if type(value) is not int or not 1 <= value <= 2**31 - 1:
        raise ConfigurationError(f"{field}: требуется положительное целое число")
    return value


def _launch_config(value: object) -> LaunchConfig:
    table = _mapping(value, set(LaunchConfig.__dataclass_fields__), "launch")
    bundle = _absolute_path(table.get("bundle"), "launch.bundle")
    profile = table.get("profile")
    if profile not in ("cpu", "cuda132"):
        raise ConfigurationError("launch.profile: требуется cpu или cuda132")
    threads = _positive_int(table.get("threads"), "launch.threads")
    context = _positive_int(table.get("context_size", LaunchConfig.context_size), "launch.context_size")
    gpu, layers = table.get("gpu"), table.get("gpu_layers")
    if profile == "cuda132":
        if not isinstance(gpu, str) or not GPU_UUID.fullmatch(gpu):
            raise ConfigurationError("launch.gpu: требуется UUID видеокарты")
        _positive_int(layers, "launch.gpu_layers")
    elif gpu is not None or layers is not None:
        raise ConfigurationError("launch.gpu: параметры GPU применяются только к cuda132")
    return LaunchConfig(bundle, profile, threads, gpu, layers, context)


def _limits_config(value: object) -> Limits:
    """Проверить лимиты в точных типах и применить значения CPU по умолчанию."""
    defaults = Limits()
    table = _mapping(value, set(Limits.__dataclass_fields__), "limits")
    for field, default in vars(defaults).items():
        item = table.get(field, default)
        if type(default) is int:
            valid = type(item) is int and item >= 1
            if field == "pool_limit":
                valid = valid and item > PUBLIC_SEARCH_LIMIT
        elif field == "default_min_score":
            valid = type(item) in (int, float) and 0 <= item <= 1
        else:
            valid = type(item) in (int, float) and 0 < item <= sys.float_info.max and isfinite(item)
        if not valid:
            raise ConfigurationError(f"limits.{field}: значение вне допустимого диапазона")
    return Limits(**table)


def _read_config(path: Path | None) -> tuple[Path, dict]:
    """Прочитать TOML до проверки ресурсов выбранной операции."""
    filename = _absolute_path(os.environ.get(CONFIG_ENV) if path is None else os.path.abspath(path), CONFIG_ENV)
    try:
        with filename.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise ConfigurationError("MCP_RAG_CONFIG: требуется читаемый TOML v1") from None
    config = _mapping(raw, {
        "config_version", "source_root", "state_dir", "diagnostics_path", "qdrant", "inference", "extract", "limits",
        "mcp_config", "launch", "acceptance",
    }, "config")
    if type(config.get("config_version")) is not int or config["config_version"] != 1:
        raise ConfigurationError("config_version: требуется версия 1")
    return filename, config


def _storage_config(filename: Path, config: dict) -> StorageConfig:
    # Исторические версии и перестроение индекса работают и после размонтирования источников.
    source = _absolute_path(config.get("source_root"), "source_root").resolve()
    if source.exists() and not source.is_dir():
        raise ConfigurationError("source_root: требуется каталог")

    state = _existing_path(config.get("state_dir"), "state_dir", directory=True)
    diagnostics = _absolute_path(config.get("diagnostics_path"), "diagnostics_path")
    diagnostics = _existing_path(str(diagnostics.parent), "diagnostics_path", directory=True) / diagnostics.name
    if os.path.lexists(diagnostics) and not stat.S_ISREG(diagnostics.lstat().st_mode):
        raise ConfigurationError("diagnostics_path: требуется обычный файл журнала")
    if any(item.is_relative_to(source) for item in (filename.resolve(), state, diagnostics)):
        raise ConfigurationError("source_root: служебные файлы должны быть вне корпуса")
    return StorageConfig(source, state, diagnostics, _limits_config(config.get("limits", {})))


def load_storage_config(path: Path | None = None) -> StorageConfig:
    """Загрузить настройки SQLite без открытия ключа Qdrant, весов и ведомости."""
    return _storage_config(*_read_config(path))


def load_runtime_dir(path: Path | None = None) -> Path:
    """Разрешить остановку служб, даже если исходники или модели уже сняты."""
    _, raw = _read_config(path)
    inference = raw.get("inference")
    return _private_runtime(inference.get("runtime_dir") if isinstance(inference, dict) else None)


def load_config(path: Path | None = None) -> RagConfig:
    """Загрузить настройки индексации, поиска и операторских команд из TOML v1."""
    filename, config = _read_config(path)
    storage = _storage_config(filename, config)
    qdrant = _mapping(config.get("qdrant"), {"url", "api_key_file"}, "qdrant")
    key = _absolute_path(qdrant.get("api_key_file"), "qdrant.api_key_file")
    read_qdrant_key(key)
    qdrant_config = QdrantConfig(loopback_origin(qdrant.get("url"), "qdrant.url"), key)

    inference = _mapping(config.get("inference"), {
        "embed_url", "rerank_url", "describe_url", "generator_url", "artifact_lock", "runtime_dir",
    }, "inference")
    lock = _existing_path(inference.get("artifact_lock"), "inference.artifact_lock", directory=False)
    load_artifact_lock(lock)
    runtime = _private_runtime(inference.get("runtime_dir"))
    inference_config = InferenceConfig(
        *(loopback_origin(inference.get(field), f"inference.{field}")
          for field in ("embed_url", "rerank_url", "describe_url")),
        lock, runtime, loopback_origin(inference["generator_url"], "inference.generator_url")
        if "generator_url" in inference else None,
    )
    extract = _mapping(config.get("extract"), set(ExtractConfig.__dataclass_fields__), "extract")
    extract_config = _extract_config(extract)
    mcp_config = None
    if "mcp_config" in config:
        value = config["mcp_config"]
        if not isinstance(value, str) or not value or "\x00" in value:
            raise ConfigurationError("mcp_config: требуется путь к TOML сервера")
        mcp_config = (filename.parent / value).resolve()
    launch = _launch_config(config["launch"]) if "launch" in config else None
    acceptance = None
    if "acceptance" in config:
        table = _mapping(config["acceptance"], set(AcceptanceConfig.__dataclass_fields__), "acceptance")
        acceptance = AcceptanceConfig(
            _absolute_path(table.get("fixtures"), "acceptance.fixtures"),
            _absolute_path(table.get("report"), "acceptance.report"),
            local_mcp_url(table["mcp_url"]) if "mcp_url" in table else None,
        )
    service_paths = (mcp_config, key.resolve(), lock, runtime, launch.bundle if launch else None,
                     acceptance.report if acceptance else None, *(
        getattr(extract_config, field)
        for field in ("docling_model_dir", "layout_model_dir", "formula_model_dir", "tessdata_dir")
    ))
    if any(item is not None and item.resolve().is_relative_to(storage.source_root) for item in service_paths):
        raise ConfigurationError("source_root: служебные файлы должны быть вне корпуса")
    return RagConfig(storage.source_root, storage.state_dir, storage.diagnostics_path, qdrant_config,
                     inference_config, extract_config, storage.limits, mcp_config, launch, acceptance)
