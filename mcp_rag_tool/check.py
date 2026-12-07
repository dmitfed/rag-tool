"""Локальные команды управляемого запуска и аттестации офлайн-моделей."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from time import monotonic

from mcp_offline_core.configuration import ConfigurationError as CoreConfigurationError, load_configuration

from .config import (
    CONFIG_ENV, ConfigurationError, RagConfig, load_artifact_lock, load_config, load_runtime_dir,
    local_mcp_url, loopback_origin, operator_value,
)
from .diagnostics import Code, Operation, Stage, record_event
from .extract.office_runtime import OfficeRuntimeError, probe_office
from .inference import InferenceClient, InferenceError, profile_from_lock
from .model_runtime import (
    ATTESTATION_FILE, RUNTIME_FILE, RuntimeErrorCode, check_runtime_config, hash_file, launch, read_private_json,
    runtime_lock, stop, supervise, verify_runtime, write_private_json,
)


def _description_probe_image() -> bytes:
    """Создать локальный красный PNG для контроля зрения и проектора."""
    from PIL import Image

    with BytesIO() as data:
        Image.new("RGB", (96, 96), (245, 0, 0)).save(data, format="PNG")
        return data.getvalue()


def preflight(config: RagConfig, target: str, generator_url: str) -> dict:
    """Сверить активный профиль с эталонами и опубликовать атомарную аттестацию.

    Запросы и документы проходят тот же метод подготовки, что и рабочие
    вызовы. Сбой любой роли или безопасного запуска Writer оставляет
    попытку без новой аттестации.
    """
    generator_url = loopback_origin(generator_url, "generator_url")
    runtime = config.inference.runtime_dir
    with runtime_lock(runtime):
        record, record_sha256 = read_private_json(runtime / RUNTIME_FILE)
        lock_path = config.inference.artifact_lock
        lock_sha256 = hash_file(lock_path)
        lock = load_artifact_lock(lock_path)
        profile = profile_from_lock(lock)
        if (record.get("target") != target or record.get("profile_id") != profile.profile_id
                or record.get("artifact_lock_sha256") != lock_sha256):
            raise RuntimeErrorCode("runtime_profile_mismatch")
        check_runtime_config(config, record, generator_url=generator_url)
        verify_runtime(record)
        binary_key = "llama_cpu" if target == "cpu" else "llama_cuda132"
        try:
            binary_digest = lock["artifacts"][binary_key]["sha256"]
            binaries = {Path(record["roles"][key]["binary"]) for key in record["roles"]}
            if len(binaries) != 1 or record["binary_sha256"] != binary_digest:
                raise RuntimeErrorCode("runtime_binary_digest")
            if hash_file(binaries.pop()) != binary_digest:
                raise RuntimeErrorCode("runtime_binary_digest")
            checks = lock["checks"]
            tolerance = checks["embedding_abs_tolerance"]
            probes = checks["embedding"]
            if type(tolerance) not in (int, float) or not 0 < tolerance <= 0.01:
                raise RuntimeErrorCode("preflight_embedding_references")
            if {probe["kind"] for probe in probes} != {"query", "document"}:
                raise RuntimeErrorCode("preflight_embedding_references")
        except (KeyError, TypeError):
            raise RuntimeErrorCode("preflight_references") from None

        client = InferenceClient(config.inference, profile, generator_url=generator_url)
        deadline = monotonic() + config.limits.preflight_timeout_seconds
        try:
            for probe in probes:
                expected = probe["vector"]
                if len(expected) != profile.dimension or any(
                    type(item) not in (float, int) or not -1.00001 <= item <= 1.00001 for item in expected
                ):
                    raise RuntimeErrorCode("preflight_embedding_references")
                (actual,) = client.embed([probe["text"]], query=probe["kind"] == "query", deadline=deadline)
                if max(abs(value - reference) for value, reference in zip(actual, expected)) > tolerance:
                    raise RuntimeErrorCode("preflight_embedding_values")

            pair = checks["reranker"]
            scores = client.rerank(pair["query"], pair["documents"], deadline)
            expected_first = pair["expected_first"]
            if (len(scores) < 2 or type(expected_first) is not int or not 0 <= expected_first < len(scores)
                    or any(scores[expected_first] <= score for index, score in enumerate(scores)
                           if index != expected_first)):
                raise RuntimeErrorCode("preflight_reranker_pair")
            color = client.describe("What is the dominant color? Answer with one word.", deadline,
                                    image=_description_probe_image(), max_tokens=24)
            if checks["describe"]["reference_response"].casefold() not in color.casefold():
                raise RuntimeErrorCode("preflight_description")
            answer = client.generate("What is 19 + 23? Reply with the number only.", deadline, max_tokens=24)
            if checks["generator"]["reference_response"] not in answer:
                raise RuntimeErrorCode("preflight_generator")
        except (KeyError, TypeError):
            raise RuntimeErrorCode("preflight_references") from None

        try:
            probe_office(timeout=config.limits.office_probe_timeout_seconds, office=config.extract.office)
        except OfficeRuntimeError:
            raise RuntimeErrorCode("preflight_word_isolation") from None
        verify_runtime(record)
        _, current_record_sha256 = read_private_json(runtime / RUNTIME_FILE)
        if current_record_sha256 != record_sha256 or hash_file(lock_path) != lock_sha256:
            raise RuntimeErrorCode("runtime_changed")
        result = {
            "schema_version": 1, "profile_id": profile.profile_id, "runtime_id": record["runtime_id"],
            "runtime_sha256": record_sha256, "artifact_lock_sha256": lock_sha256, "target": target,
            "reranker_sha256": lock["artifacts"]["reranker"]["sha256"],
        }
        write_private_json(runtime / ATTESTATION_FILE, result)
        return result


def _acceptance_endpoint(config: RagConfig, argument: str | None) -> str:
    """Использовать опубликованный адрес для порта 0 либо статический адрес из TOML ядра."""
    configured = config.acceptance.mcp_url if config.acceptance else None
    explicit = local_mcp_url(argument) if argument is not None else None
    endpoint = operator_value("acceptance.mcp_url", configured, explicit, required=False)
    if endpoint is not None:
        return endpoint
    path = operator_value("mcp_config", config.mcp_config, None)
    server = load_configuration(path).server
    if not server.port:
        raise ConfigurationError("acceptance.mcp_url: укажите URL, опубликованный для server.port = 0")
    return local_mcp_url(f"http://{server.advertised_host}:{server.port}{server.path}")


def main() -> None:
    """Запустить, аттестовать или безопасно остановить четыре локальные роли."""
    if sys.argv[1:] == ["_supervise"]:
        supervise()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("launch")
    probe = commands.add_parser("preflight")
    acceptance = commands.add_parser("acceptance")
    end = commands.add_parser("stop")
    for command in (start, probe, acceptance, end):
        command.add_argument("--config", type=Path, help=f"путь к TOML модуля (по умолчанию из {CONFIG_ENV})")
        command.add_argument("--runtime-dir", type=Path)
    for command in (start, probe, acceptance):
        command.add_argument("--profile", choices=("cpu", "cuda132"))
        command.add_argument("--generator-url")
    start.add_argument("--bundle", type=Path)
    start.add_argument("--gpu")
    start.add_argument("--gpu-layers", type=int)
    start.add_argument("--threads", type=int)
    acceptance.add_argument("--mcp-url")
    acceptance.add_argument("--fixtures", type=Path)
    acceptance.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = None
    try:
        if args.command == "stop":
            # Старая форма stop --runtime-dir применяется и после удаления TOML.
            if args.runtime_dir is not None and args.config is None:
                stop(args.runtime_dir)
            else:
                stop(operator_value("inference.runtime_dir", load_runtime_dir(args.config), args.runtime_dir))
            return
        config = load_config(args.config)
        operator_value("inference.runtime_dir", config.inference.runtime_dir, args.runtime_dir)
        settings = config.launch
        target = operator_value("launch.profile", settings.profile if settings else None, args.profile)
        generator = config.inference.generator_endpoint(args.generator_url)
        if args.command == "launch":
            bundle = operator_value("launch.bundle", settings.bundle if settings else None, args.bundle)
            threads = operator_value("launch.threads", settings.threads if settings else None, args.threads, required=False)
            gpu = operator_value("launch.gpu", settings.gpu if settings else None, args.gpu, required=False)
            layers = operator_value("launch.gpu_layers", settings.gpu_layers if settings else None,
                                    args.gpu_layers, required=False)
            result = launch(config, bundle, target, generator, gpu=gpu, layers=layers,
                            threads=4 if threads is None else threads)
        elif args.command == "acceptance":
            from .acceptance import acceptance_report

            run = config.acceptance
            fixtures = operator_value("acceptance.fixtures", run.fixtures if run else None, args.fixtures)
            report = operator_value("acceptance.report", run.report if run else None, args.report)
            passed = acceptance_report(config, _acceptance_endpoint(config, args.mcp_url), generator, fixtures, target, report)
            if not passed:
                raise RuntimeErrorCode("acceptance_incomplete")
            return
        else:
            result = preflight(config, target, generator)
    except (ConfigurationError, CoreConfigurationError, RuntimeErrorCode, InferenceError, OSError) as error:
        if config is not None:
            record_event(config.diagnostics_path, Operation(args.command), Stage.PROFILE, Code.PROFILE_MISMATCH)
        message = "runtime_os_error" if isinstance(error, OSError) else str(error)
        parser.exit(1, message + "\n")
    print(json.dumps({"status": "ok", "profile_id": result["profile_id"]}))


if __name__ == "__main__":
    main()
