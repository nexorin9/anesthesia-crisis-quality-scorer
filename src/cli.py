"""
CLI主入口 - 麻醉危机处理质量量化评分与复盘系统
支持 analyze、report、serve 命令，使用 Rich 实现彩色输出
"""
import sys
import argparse
from typing import Optional, List
from datetime import datetime

# 尝试导入 Rich，如果不可用则使用普通输出
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.markdown import Markdown
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    Console = None


class CLIConsole:
    """CLI 控制台输出封装"""

    def __init__(self):
        if RICH_AVAILABLE:
            self.console = Console()
        else:
            self.console = None

    def print(self, text: str, style: Optional[str] = None):
        if self.console:
            if style:
                # Map common style names to valid Rich styles
                style_map = {
                    "error": "bold red",
                    "success": "bold green",
                    "warning": "bold yellow",
                    "info": "bold blue"
                }
                mapped_style = style_map.get(style, style)
                self.console.print(text, style=mapped_style)
            else:
                self.console.print(text)
        else:
            print(text)

    def print_panel(self, title: str, content: str, style: str = "blue"):
        if self.console:
            self.console.print(Panel(content, title=title, style=style))
        else:
            print(f"=== {title} ===\n{content}")

    def print_table(self, title: str, headers: List[str], rows: List[List[str]]):
        if self.console:
            table = Table(title=title)
            for header in headers:
                table.add_column(header)
            for row in rows:
                table.add_row(*[str(c) for c in row])
            self.console.print(table)
        else:
            header_line = " | ".join(headers)
            print(f"\n=== {title} ===")
            print(header_line)
            print("-" * len(header_line))
            for row in rows:
                print(" | ".join([str(c) for c in row]))


# 全局控制台实例
cli_console = CLIConsole()


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """
    解析命令行参数

    Args:
        args: 命令行参数列表（None 则使用 sys.argv）

    Returns:
        解析后的参数命名空间
    """
    parser = argparse.ArgumentParser(
        prog="anesthesia-crisis-quality-scorer",
        description="麻醉危机处理质量量化评分与复盘系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  %(prog)s analyze data/session.json --format json
  %(prog)s report --input results/ --output report.html
  %(prog)s serve --port 8080
        """
    )

    # 添加子命令
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # analyze 命令
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="分析波形数据文件"
    )
    analyze_parser.add_argument(
        "input",
        help="输入波形数据文件路径 (JSON/CSV)"
    )
    analyze_parser.add_argument(
        "--format",
        choices=["json", "csv"],
        default="json",
        help="输入文件格式 (默认: json)"
    )
    analyze_parser.add_argument(
        "--output",
        "-o",
        help="输出结果文件路径 (可选)"
    )
    analyze_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="显示详细输出"
    )

    # report 命令
    report_parser = subparsers.add_parser(
        "report",
        help="生成可视化报告"
    )
    report_parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="输入分析结果文件路径"
    )
    report_parser.add_argument(
        "--output",
        "-o",
        default="report.html",
        help="输出 HTML 报告路径 (默认: report.html)"
    )
    report_parser.add_argument(
        "--template",
        "-t",
        help="自定义 HTML 模板路径 (可选)"
    )
    report_parser.add_argument(
        "--department",
        "-d",
        help="指定科室筛选 (可选)"
    )

    # serve 命令
    serve_parser = subparsers.add_parser(
        "serve",
        help="启动简易 Web 服务"
    )
    serve_parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="服务端口 (默认: 8080)"
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="服务地址 (默认: 127.0.0.1)"
    )
    serve_parser.add_argument(
        "--directory",
        "-d",
        default=".",
        help="静态文件目录 (默认: 当前目录)"
    )

    # 通用参数
    parser.add_argument(
        "--config",
        help="配置文件路径 (YAML)"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="日志级别 (默认: INFO)"
    )

    return parser.parse_args(args)


def validate_input_files(files: List[str]) -> tuple[bool, List[str]]:
    """
    验证输入文件是否存在且可读

    Args:
        files: 文件路径列表

    Returns:
        (是否有效, 错误信息列表)
    """
    import os

    errors = []
    for filepath in files:
        if not os.path.exists(filepath):
            errors.append(f"文件不存在: {filepath}")
        elif not os.path.isfile(filepath):
            errors.append(f"不是有效文件: {filepath}")
        elif not os.access(filepath, os.R_OK):
            errors.append(f"文件不可读: {filepath}")

    return len(errors) == 0, errors


def add_analyze_command(console: CLIConsole, args: argparse.Namespace):
    """
    执行 analyze 子命令

    Args:
        console: 控制台实例
        args: 解析后的参数
    """
    console.print(f"[bold blue]分析波形数据:[/bold blue] {args.input}")

    # 验证输入文件
    is_valid, errors = validate_input_files([args.input])
    if not is_valid:
        for error in errors:
            console.print(f"[bold red]错误:[/bold red] {error}", style="error")
        sys.exit(1)

    # 使用 AnalyzeCommand 执行分析
    try:
        # 尝试相对导入（作为包导入时）
        try:
            from .cli.commands.analyze import AnalyzeCommand
        except ImportError:
            # 尝试绝对导入（直接运行时）
            from src.cli.commands.analyze import AnalyzeCommand

        analyzer = AnalyzeCommand(console=console)
        result = analyzer.execute(
            input_file=args.input,
            file_format=args.format,
            output_file=args.output,
            verbose=args.verbose
        )

        if result.get("status") == "error":
            sys.exit(1)

        console.print(f"[bold green]✓[/bold green] 分析完成", style="success")

    except Exception as e:
        console.print(f"[bold red]错误:[/bold red] 分析失败: {str(e)}", style="error")
        sys.exit(1)


def add_report_command(console: CLIConsole, args: argparse.Namespace):
    """
    执行 report 子命令

    Args:
        console: 控制台实例
        args: 解析后的参数
    """
    console.print(f"[bold blue]生成报告:[/bold blue] {args.input} -> {args.output}")

    # 验证输入文件
    is_valid, errors = validate_input_files([args.input])
    if not is_valid:
        for error in errors:
            console.print(f"[bold red]错误:[/bold red] {error}", style="error")
        sys.exit(1)

    # 使用 ReportCommand 执行报告生成
    try:
        # 尝试相对导入（作为包导入时）
        try:
            from .cli.commands.report import ReportCommand
        except ImportError:
            # 尝试绝对导入（直接运行时）
            from src.cli.commands.report import ReportCommand

        reporter = ReportCommand(console=console)
        result = reporter.execute(
            input_file=args.input,
            output_file=args.output,
            template_file=args.template,
            department=args.department
        )

        if result.get("status") == "error":
            console.print(f"[bold red]错误:[/bold red] {result.get('error')}", style="error")
            sys.exit(1)

        console.print(f"[bold green]✓[/bold green] 报告生成完成: {result.get('output_file')}", style="success")

    except Exception as e:
        console.print(f"[bold red]错误:[/bold red] 报告生成失败: {str(e)}", style="error")
        sys.exit(1)


def add_serve_command(console: CLIConsole, args: argparse.Namespace):
    """
    执行 serve 子命令

    Args:
        console: 控制台实例
        args: 解析后的参数
    """
    console.print(f"[bold blue]启动 Web 服务:[/bold blue] http://{args.host}:{args.port}")
    console.print(f"[dim]静态文件目录: {args.directory}[/dim]")

    # TODO: 实际服务启动逻辑由 src/cli/commands/serve.py 实现
    console.print(f"[yellow]注意:[/yellow] Web 服务功能由 serve.py 模块实现", style="warning")
    console.print(f"[green]✓[/green] 服务启动命令已接收", style="success")


def main():
    """
    CLI 主函数
    """
    args = parse_args()

    # 如果没有子命令，显示帮助信息
    if args.command is None:
        parse_args(["--help"])

    console = CLIConsole()

    # 根据子命令分发处理
    if args.command == "analyze":
        add_analyze_command(console, args)
    elif args.command == "report":
        add_report_command(console, args)
    elif args.command == "serve":
        add_serve_command(console, args)
    else:
        console.print("[bold red]未知命令[/bold red]", style="error")
        parse_args(["--help"])
        sys.exit(1)


if __name__ == "__main__":
    main()