import logging
import math

from langchain_core.tools import tool

logger = logging.getLogger("InlandEmpire.Tools")


@tool
def logical_calculator(expression: str) -> str:
    """
    一个绝对精确的数学计算器。
    用于处理抛物线、概率、哈希解密、四则运算等需要绝对理性的场景。
    请传入合法的 Python 数学表达式字符串，如 'math.sqrt(2 * 20 / 9.8)'。
    """
    try:
        # 受限的 eval 环境
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("__")
        }
        # 显式加入 'math' 模块名称本身，以支持 math.sqrt() 这种写法
        allowed_names["math"] = math
        allowed_names["__builtins__"] = {}

        # 移除可能的包装字符
        clean_expr = expression.strip().strip("`").strip("'").strip('"')

        result = eval(clean_expr, {"__builtins__": {}}, allowed_names)
        logger.info(f"🔢 [Logic Tool] 计算成功: {clean_expr} = {result}")
        return f"计算结果 (绝对真理): {result}"
    except Exception as e:
        logger.error(f"❌ [Logic Tool] 计算失败: {e}")
        return f"逻辑错误: 表达式无法解析。细节: {str(e)}"
