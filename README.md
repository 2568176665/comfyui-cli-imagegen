# CLI Image Generator

ComfyUI 自定义节点，通过本机 Codex CLI 生成图片。需要在运行 ComfyUI 的环境中安装并登录 `codex`，且在 `PATH` 中可找到该命令；CLI 账户和配置须支持图片生成。

重启 ComfyUI 后添加 `CLI 图像生成器 (CLI Image Generator)` 节点。输入提示词和超时时间，可选连接一批参考图、填写额外的 Codex 参数，或启用“保留临时文件”。额外参数按命令行参数解析，例如 `-m model-name`。节点每次执行都会重新生成，输出 RGB 图片和 CLI 的 stdout、stderr；出错时工作流中断并显示日志。

每次执行使用独立临时目录，默认在结束后清理；启用 `keep_temp` 时，目录路径会打印到 ComfyUI 终端。Codex 需要将生成图片保存到指定工作目录，节点会递归选择其中修改时间最新的 PNG、JPEG 或 WebP 图片。实际生成效果和是否成功保存取决于 Codex、模型及其配置。
