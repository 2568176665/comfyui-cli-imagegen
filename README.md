# CLI Image Generator

ComfyUI 自定义节点，通过本机 Codex CLI 或 Antigravity CLI 生成图片。需要在运行 ComfyUI 的环境中安装并登录所选 CLI，且在 `PATH` 中可找到 `codex` 或 `agy`；CLI 账户、模型和配置须支持图片生成。

重启 ComfyUI 后添加 `CLI 图像生成器 (CLI Image Generator)` 节点。输入提示词和超时时间，可选连接一批参考图、填写额外的 Codex 参数，或启用“保留临时文件”。额外参数按命令行参数解析，例如 `-m model-name`。节点每次执行都会重新生成，输出 RGB 图片和 CLI 的 stdout、stderr；出错时工作流中断并显示日志。

“调用工具”选择 `codex` 或 `antigravity`，默认为 `codex`；“选择模型”中选择对应工具的模型或“默认”。“自定义模型名称”非空时优先使用其内容，覆盖下拉选择；名称传给 CLI 的 `--model`。Codex 下拉选项来自本机 `CODEX_HOME/models_cache.json`（默认 `~/.codex/models_cache.json`），无缓存时可手动输入；Antigravity 选项为已检测到的模型，实际可用性以 `agy models` 为准。两者均为对话模型，并非生图工具的模型选择。附加参数须符合所选工具的参数格式。Antigravity CLI 没有提供图片附件参数，节点会在提示词中提供参考图路径，能否读取参考图和生成图片取决于工具及模型。

Antigravity 如果没有写入输出目录，节点会尝试读取 CLI 回复中指向本次新建图片的唯一 artifact 文件链接。对话模型可通过 `agy models` 查询；生图模型由 Antigravity 工具选择，可能受服务容量影响。

Antigravity 调用使用临时会话设置，允许读取本次临时输入和输出目录以及写入输出目录；不会修改全局配置。CLI 的其他权限规则仍可能要求额外授权，具体以执行日志为准。

每次执行使用独立临时目录，默认在结束后清理；启用 `keep_temp` 时，目录路径会打印到 ComfyUI 终端。CLI 需要将生成图片保存到指定工作目录，节点会递归选择其中修改时间最新的 PNG、JPEG 或 WebP 图片。实际生成效果和是否成功保存取决于 CLI、模型及其配置。

Codex 使用 JSONL 日志。当 Windows 无法读取工作目录中的图片时，节点会尝试按本次会话 ID 和文件大小定位 Codex 保存的唯一原图；找不到唯一匹配则报错。回退到原图时，CLI 后续对图片的处理可能不会反映在输出中，终端会显示提示。
