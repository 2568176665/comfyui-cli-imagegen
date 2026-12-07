import os
import json
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy as np
import torch
from PIL import Image
from comfy_api.latest import io


def _model_options():
    options = ["默认"]
    codex_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        data = json.loads((codex_home / "models_cache.json").read_text(encoding="utf-8"))
        models = data.get("models", [])
        options.extend(f"codex: {item['slug']}" for item in models
                       if isinstance(item, dict) and item.get("visibility") == "list"
                       and isinstance(item.get("slug"), str) and item["slug"])
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    options.extend(f"antigravity: gemini-4-hydrogen-{level}"
                   for level in ("high", "xhigh", "medium", "low"))
    return options


def _split_args(value):
    args = shlex.split(value, posix=os.name != "nt")
    if os.name == "nt":
        args = [arg[1:-1] if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "\"'" else arg for arg in args]
    return args


def _log_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _codex_original(stdout, output_path):
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "thread.started":
            try:
                thread_id = str(uuid.UUID(event["thread_id"]))
            except (KeyError, ValueError, TypeError, AttributeError):
                return None
            codex_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
            image_dir = codex_home / "generated_images" / thread_id
            candidates = [p for p in image_dir.glob("*") if p.is_file()
                          and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                          and p.stat().st_size == output_path.stat().st_size]
            return candidates[0] if len(candidates) == 1 else None
    return None


def _antigravity_artifact(stdout, started_ns):
    root = (Path.home() / ".gemini" / "antigravity-cli" / "brain").resolve()
    candidates = set()
    for uri in re.findall(r"file://[^\s)\]>\"']+", stdout):
        parts = urlsplit(uri)
        if parts.netloc not in ("", "localhost"):
            continue
        path = Path(url2pathname(parts.path)).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        if path.is_file() and path.stat().st_mtime_ns >= started_ns:
            candidates.add(path)
    return next(iter(candidates)) if len(candidates) == 1 else None


class CLIImageGenerator(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CLIImageGenerator", display_name="CLI 图像生成器 (CLI Image Generator)", category="image",
            inputs=[
                io.String.Input("prompt", display_name="提示词", multiline=True),
                io.Int.Input("timeout", display_name="超时时间（秒）", default=180, min=1),
                io.Image.Input("reference_image", display_name="参考图", optional=True),
                io.String.Input("extra_args", display_name="附加参数", default="", optional=True),
                io.Boolean.Input("keep_temp", display_name="保留临时文件", default=False, optional=True),
                io.Combo.Input("provider", options=["codex", "antigravity"], display_name="调用工具", optional=True),
                io.String.Input("model", display_name="自定义模型名称", default="", optional=True),
                io.Combo.Input("model_choice", options=_model_options(), display_name="选择模型", optional=True),
            ],
            outputs=[io.Image.Output(display_name="图像"), io.String.Output(display_name="执行日志")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, prompt, timeout, reference_image=None, extra_args="", keep_temp=False,
                provider="codex", model="", model_choice="默认"):
        if provider not in ("codex", "antigravity"):
            raise ValueError(f"Unsupported CLI: {provider}")
        model = model.strip()
        if not model and model_choice != "默认":
            prefix = f"{provider}: "
            if not model_choice.startswith(prefix):
                raise ValueError(f"Selected model does not match {provider}. Choose a matching model or use the default.")
            model = model_choice[len(prefix):]
        cli_name = "codex" if provider == "codex" else "agy"
        executable = shutil.which(cli_name)
        if not executable:
            raise RuntimeError(f"Cannot find {cli_name} on PATH. Install it and restart ComfyUI.")

        temp_dir = Path(tempfile.mkdtemp(prefix="comfyui_cli_imagegen_")).resolve()
        try:
            input_dir = temp_dir / "input"
            output_dir = temp_dir / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            if provider == "codex":
                command = [executable, "exec", "--json", "--enable", "image_generation", "--skip-git-repo-check",
                           "--ephemeral", "-s", "workspace-write", "-C", str(output_dir)]
            else:
                settings = {"permissions": {"allow": [f"read_file({input_dir.as_posix()})",
                                                       f"read_file({output_dir.as_posix()})",
                                                       f"write_file({output_dir.as_posix()})"]}}
                command = [executable, "--settings", json.dumps(settings, ensure_ascii=False)]
            if model:
                command.extend(["--model", model])
            command.extend(_split_args(extra_args))
            references = []
            if reference_image is not None:
                for index, image in enumerate(reference_image):
                    pixels = np.clip(image.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                    path = input_dir / f"reference_{index}.png"
                    Image.fromarray(pixels).save(path)
                    references.append(path)
            full_prompt = (f"{prompt}\n\nSave the final generated image as a PNG file "
                           "inside the current working directory.")
            if provider == "codex":
                for path in references:
                    command.extend(["-i", str(path)])
                command.append("-")
                stdin_options = {"input": full_prompt}
            else:
                full_prompt += f"\nThe output directory is: {output_dir}"
                if references:
                    full_prompt += "\nUse these reference images:\n" + "\n".join(str(path) for path in references)
                full_prompt += "\nIf the image tool saves an artifact elsewhere, return its exact file:// URL."
                command.extend(["-p", full_prompt])
                stdin_options = {"stdin": subprocess.DEVNULL}
            try:
                started_ns = time.time_ns()
                result = subprocess.run(command, cwd=output_dir, capture_output=True, text=True,
                                        encoding="utf-8", errors="replace", timeout=timeout, shell=False,
                                        **stdin_options)
            except subprocess.TimeoutExpired as exc:
                log = _log_text(exc.stdout) + _log_text(exc.stderr)
                message = f"{cli_name} timed out after {timeout} seconds.\n{log}"
                print(message, flush=True)
                raise RuntimeError(message) from exc
            except OSError as exc:
                raise RuntimeError(f"Could not start {cli_name}: {exc}") from exc

            log = result.stdout + result.stderr
            if result.returncode:
                message = f"{cli_name} exited with code {result.returncode}.\n{log}"
                print(message, flush=True)
                raise RuntimeError(message)
            images = [path for path in output_dir.rglob("*")
                      if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
            if not images and provider == "antigravity":
                artifact = _antigravity_artifact(result.stdout, started_ns)
                if artifact:
                    images = [artifact]
            if not images:
                message = f"{cli_name} exited successfully but generated no image in {output_dir}.\n{log}"
                print(message, flush=True)
                raise RuntimeError(message)
            output_path = max(images, key=lambda path: path.stat().st_mtime_ns)
            try:
                image = Image.open(output_path)
            except PermissionError as exc:
                original = _codex_original(result.stdout, output_path) if provider == "codex" else None
                if original is None:
                    raise RuntimeError(f"Cannot read generated image {output_path}; no uniquely matching "
                                       f"Codex original was found.\n{log}") from exc
                print(f"CLI Image Generator: output is inaccessible; using Codex original {original}. "
                      "Post-processing may not be reflected.", flush=True)
                image = Image.open(original)
            with image:
                pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            return io.NodeOutput(torch.from_numpy(pixels).unsqueeze(0), log)
        finally:
            if keep_temp:
                print(f"CLI Image Generator temporary directory: {temp_dir}", flush=True)
            else:
                shutil.rmtree(temp_dir)
