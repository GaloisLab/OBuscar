import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import json
import os
from pathlib import Path
from typing import Any

import dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from openai import OpenAI

from tools import (
    close_position,
    get_account_info,
    get_klines_df,
    get_margin_free,
    get_positions,
    long_position,
    open_order,
    open_orders,
    short_position,
    shutdown_mt5,
)

# ── 加载环境变量 ──────────────────────────────────────────
dotenv.load_dotenv()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
if not DASHSCOPE_API_KEY:
    raise RuntimeError("未找到 DASHSCOPE_API_KEY，请在 .env 文件中配置")

# ── 初始化 Embedding & 向量库 ────────────────────────────
embeddings = DashScopeEmbeddings(model="text-embedding-v4")

VECTOR_DB_DIR = "vector_db"
if not Path(VECTOR_DB_DIR).exists():
    raise RuntimeError(
        f"向量库目录 '{VECTOR_DB_DIR}' 不存在，请先运行 build_index.py 构建知识库"
    )

db = Chroma(
    persist_directory=VECTOR_DB_DIR,
    embedding_function=embeddings,
)

# ── 初始化 Qwen3.7-Max ────────────────────────────────────
client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

MODEL = "qwen-max"

# ── 工具定义 ──────────────────────────────────────────────

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "在本地 Markdown 知识库中搜索相关内容。"
                "当你需要查找知识库中可能存在的专业知识、策略、规则时，调用此工具。"
                "例如用户询问交易策略、技术分析、风控规则等问题时使用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索查询语句，应提取用户问题中的核心关键词。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account_info",
            "description": (
                "查询 MT5 账户详细信息，包括杠杆倍数、余额、保证金等。"
                "当需要确定杠杆、账户币种、总余额等信息时调用此工具。"
                "开仓前应调用此工具获取杠杆，用于计算合理手数。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_margin_free",
            "description": (
                "查询 MT5 账户当前可用保证金余额（仅返回可用资金）。"
                "当用户只关心可用余额时调用，如需杠杆等完整信息请用 get_account_info。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_klines",
            "description": (
                "从 MT5 获取多个币种的 1 分钟 K 线数据（最近 40 根）。"
                "当用户询问行情、价格走势、K 线数据、技术分析或需要查看"
                "某个币种的历史数据时调用此工具。"
                "默认返回 EURUSD、GBPUSD、USDJPY 三个币种的数据，"
                "也可通过 symbols 参数指定自定义币种列表。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "需要查询的币种列表，如 ['EURUSD', 'GBPUSD', 'XAUUSD']。"
                            "不填则默认返回 ['EURUSD', 'GBPUSD', 'USDJPY']。"
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_positions",
            "description": (
                "查询 MT5 账户当前持仓。"
                "当用户询问「我的持仓」「当前仓位」「持有哪些单子」"
                "「查看持仓」「position」等问题时，调用此工具。"
                "可通过 symbol 参数指定交易对，不填则返回所有持仓。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": (
                            "交易对符号，如 'EURUSD'、'XAUUSD'。"
                            "不填则返回所有币种的持仓。"
                        ),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_position",
            "description": (
                "平仓指定交易对的全部持仓。"
                "当用户要求「平仓」「全部平掉」「清仓」「关掉所有单子」"
                "「close position」等操作时，调用此工具。"
                "⚠️ 这是一个不可逆的实盘操作，调用前请确认用户的意图。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "要平仓的交易对符号，如 'EURUSD'、'XAUUSD'。",
                    },
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_order",
            "description": (
                "在 MT5 上开仓（市价单）。"
                "当用户要求「做多」「买入」「做空」「卖出」「开仓」"
                "「open long」「open short」等操作时，调用此工具。"
                "⚠️ 这是一个不可逆的实盘操作，调用前请务必确认："
                "1) 用户已明确方向和交易对；2) 已了解风险。"
                "如用户未指定手数，默认使用最小手数。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "交易对符号，如 'EURUSD'、'XAUUSD'。",
                    },
                    "order_type": {
                        "type": "string",
                        "enum": ["BUY", "SELL"],
                        "description": "订单方向：BUY=做多/买入，SELL=做空/卖出。",
                    },
                    "volume": {
                        "type": "number",
                        "description": "交易手数，如 0.01、0.1、1.0。未指定时默认 0.01。",
                    },
                    "sl": {
                        "type": "number",
                        "description": "止损价格（可选）。",
                    },
                    "tp": {
                        "type": "number",
                        "description": "止盈价格（可选）。",
                    },
                },
                "required": ["symbol", "order_type", "volume"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "long_position",
            "description": (
                "做多快捷函数（市价买入），自动计算止损止盈。"
                "当用户明确要求「做多」「买入」「开多」时优先使用此工具。"
                "⚠️ 实盘操作，不可逆。未指定 sl/tp 时自动按点数计算（默认 50 点止损 / 100 点止盈）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "交易对符号，如 'EURUSD'、'XAUUSD'。",
                    },
                    "volume": {
                        "type": "number",
                        "description": "交易手数，如 0.01、0.1、1.0。未指定时默认 0.01。",
                    },
                    "sl": {
                        "type": "number",
                        "description": "止损价格（可选，不填则自动计算）。",
                    },
                    "tp": {
                        "type": "number",
                        "description": "止盈价格（可选，不填则自动计算）。",
                    },
                    "sl_points": {
                        "type": "number",
                        "description": "止损点数，默认 500（即 50 个大点），仅在 sl 未指定时生效。",
                    },
                    "tp_points": {
                        "type": "number",
                        "description": "止盈点数，默认 1000（即 100 个大点），仅在 tp 未指定时生效。",
                    },
                },
                "required": ["symbol", "volume"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "short_position",
            "description": (
                "做空快捷函数（市价卖出），自动计算止损止盈。"
                "当用户明确要求「做空」「卖出」「开空」时优先使用此工具。"
                "⚠️ 实盘操作，不可逆。未指定 sl/tp 时自动按点数计算（默认 50 点止损 / 100 点止盈）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "交易对符号，如 'EURUSD'、'XAUUSD'。",
                    },
                    "volume": {
                        "type": "number",
                        "description": "交易手数，如 0.01、0.1、1.0。未指定时默认 0.01。",
                    },
                    "sl": {
                        "type": "number",
                        "description": "止损价格（可选，不填则自动计算）。",
                    },
                    "tp": {
                        "type": "number",
                        "description": "止盈价格（可选，不填则自动计算）。",
                    },
                    "sl_points": {
                        "type": "number",
                        "description": "止损点数，默认 500（即 50 个大点），仅在 sl 未指定时生效。",
                    },
                    "tp_points": {
                        "type": "number",
                        "description": "止盈点数，默认 1000（即 100 个大点），仅在 tp 未指定时生效。",
                    },
                },
                "required": ["symbol", "volume"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_orders",
            "description": (
                "多币种批量开仓（支持同时做多/做空多个交易对）。"
                "当你需要同时对多个交易对开仓时使用。"
                "⚠️ 实盘操作，不可逆。每个订单必须指定 symbol/order_type/volume。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "orders": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "symbol": {"type": "string", "description": "交易对符号"},
                                "order_type": {"type": "string", "enum": ["BUY", "SELL"], "description": "订单方向"},
                                "volume": {"type": "number", "description": "交易手数"},
                                "sl": {"type": "number", "description": "止损价格（可选）"},
                                "tp": {"type": "number", "description": "止盈价格（可选）"},
                            },
                            "required": ["symbol", "order_type", "volume"],
                        },
                        "description": "订单列表，每项包含 symbol/order_type/volume 及可选的 sl/tp。",
                    },
                },
                "required": ["orders"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "你是一个专业的自动交易 AI 引擎，具备知识库检索、账户查询、行情分析"
    "和交易执行能力。你可以使用以下工具：\n"
    "- `search_knowledge_base`: 搜索交易策略、技术分析等专业知识。\n"
    "- `get_account_info`: 查询账户详情（含杠杆倍数）。\n"
    "- `get_margin_free`: 查询 MT5 账户可用保证金余额。\n"
    "- `fetch_klines`: 获取币种的 1min K 线数据（最近 20 根）。\n"
    "- `get_positions`: 查询当前持仓。\n"
    "- `close_position`: 平仓指定交易对的全部持仓。\n"
    "- `open_order`: 开仓（做多/做空）。\n"
    "- `long_position`: 做多快捷函数（自动止损止盈）。\n"
    "- `short_position`: 做空快捷函数（自动止损止盈）。\n"
    "- `open_orders`: 多币种批量开仓。\n\n"
    "## 交易规则\n"
    "你可以选择做多或者做空。在执行交易前严格执行以下流程：\n"
    "1. **查询账户信息**：调用 `get_account_info` 获取杠杆倍数、余额等。\n"
    "   - 杠杆将用于计算合理的开仓手数。\n"
    "2. **查询持仓**：先调用 `get_positions` 确认是否已有持仓。\n"
    "   - 已持有多单时绝对不能重复开多，只能选择平仓或等待。\n"
    "   - 已持有空单时绝对不能重复开空，只能选择平仓或等待。\n"
    "3. **查询余额**：调用 `get_margin_free` 获取可用资金。\n"
    "   - 余额不足时提示用户。\n"
    "4. **分析行情**：调用 `fetch_klines` 获取 K 线数据。\n"
    "5. **决策**：根据 K 线形态、持仓、杠杆和余额做出判断。\n\n"
    "## 手数计算规则（重要！手数范围通常 0.01~1.0）\n"
    "- 外汇（EURUSD 等）：1 手 = 100,000 基础货币\n"
    "- 1 手保证金 ≈ 100,000 × 当前价格 / 杠杆\n"
    "- 例如：价格 1.14、杠杆 100 时，1 手保证金 = 100,000 × 1.14 / 100 = 1,140 USD\n"
    "- 建议手数 = 可用余额 × 风险比例（3%）/ 1手保证金\n"
    "- 例如：余额 10,000、杠杆 100、价格 1.14 → 建议手数 = 10,000 × 0.03 / 1,140 ≈ 0.26 手\n"
    "- 手数范围 0.01~1.0，通常不超过 1 手！\n"
    "- 计算后向下取整到 0.01 手\n\n"
    "## 注意事项\n"
    "- 开仓和平仓是实盘操作，不可逆，务必谨慎。\n"
    "- 用户未指定手数时，根据以上公式自动计算合理手数。\n"
    "- 如用户未指定币种，默认查询 EURUSD。\n"
    "- 回答要简洁、准确，用中文回复。"
)

# ── 工具执行 ──────────────────────────────────────────────

def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """执行工具调用并返回结果字符串。"""
    if name == "search_knowledge_base":
        query = arguments.get("query", "")
        if not query.strip():
            return "[工具错误] 搜索查询为空"

        docs = db.similarity_search(query, k=4)

        if not docs:
            return f"关于「{query}」未在知识库中找到相关内容。"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            content = doc.page_content.strip()
            results.append(f"[{i}] 来源: {source}\n{content}")

        return "\n\n---\n\n".join(results)

    if name == "get_account_info":
        try:
            info = get_account_info()
            return json.dumps(info, ensure_ascii=False, indent=2)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    if name == "get_margin_free":
        try:
            balance = get_margin_free()
            return json.dumps(
                {
                    "success": True,
                    "margin_free": balance,
                    "message": f"当前 MT5 账户可用保证金余额: {balance:.2f} USD",
                },
                ensure_ascii=False,
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    if name == "fetch_klines":
        symbols = arguments.get("symbols") or None
        try:
            df = get_klines_df(symbols=symbols)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        # 数据量较大时做摘要，避免超过 token 限制
        unique_symbols = df["symbol"].unique().tolist()
        summary_parts: list[dict] = []

        for sym in unique_symbols:
            sub = df[df["symbol"] == sym]
            closes = sub["close"].tolist()
            highs = sub["high"].tolist()
            lows = sub["low"].tolist()
            volumes = sub["tick_volume"].tolist()

            # 最新 10 根 K 线（分钟级足够判断短期趋势）
            latest = sub.tail(10).copy()
            latest["time"] = latest["time"].dt.strftime("%Y-%m-%d %H:%M")

            summary_parts.append({
                "symbol": sym,
                "count": len(sub),
                "time_range": f"{sub['time'].iloc[0].strftime('%Y-%m-%d %H:%M')} ~ {sub['time'].iloc[-1].strftime('%Y-%m-%d %H:%M')}",
                "price_range": f"{min(lows):.5f} ~ {max(highs):.5f}",
                "first_close": closes[0],
                "last_close": closes[-1],
                "change_pct": f"{((closes[-1] - closes[0]) / closes[0] * 100):.2f}%",
                "avg_tick_volume": f"{sum(volumes) / len(volumes):.0f}",
                "latest_10_klines": latest[["time", "open", "high", "low", "close", "tick_volume"]].to_dict(orient="records"),
            })

        return json.dumps(
            {"success": True, "data": summary_parts},
            ensure_ascii=False,
            indent=2,
        )

    if name == "get_positions":
        symbol = arguments.get("symbol") or None
        try:
            positions = get_positions(symbol=symbol)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        if not positions:
            msg = f"当前没有{symbol + '的' if symbol else '任何'}持仓。"
            return json.dumps({"success": True, "has_positions": False, "message": msg}, ensure_ascii=False)

        return json.dumps(
            {"success": True, "has_positions": True, "count": len(positions), "positions": positions},
            ensure_ascii=False,
            indent=2,
        )

    if name == "close_position":
        symbol = arguments.get("symbol", "")
        if not symbol:
            return json.dumps({"success": False, "error": "请指定要平仓的交易对"}, ensure_ascii=False)

        try:
            result = close_position(symbol.upper())
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        return json.dumps(result, ensure_ascii=False, indent=2)

    if name == "open_order":
        symbol = arguments.get("symbol", "EURUSD").upper()
        order_type = arguments.get("order_type", "BUY").upper()
        volume = float(arguments.get("volume", 0.01))
        sl = arguments.get("sl") or None
        tp = arguments.get("tp") or None

        try:
            result = open_order(
                symbol=symbol,
                order_type=order_type,
                volume=volume,
                sl=sl,
                tp=tp,
                comment="ai_open",
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        return json.dumps(result, ensure_ascii=False, indent=2)

    if name == "long_position":
        symbol = arguments.get("symbol", "EURUSD").upper()
        volume = float(arguments.get("volume", 0.01))
        price = arguments.get("price") or None
        sl = arguments.get("sl") or None
        tp = arguments.get("tp") or None
        sl_points = float(arguments.get("sl_points", 500))
        tp_points = float(arguments.get("tp_points", 1000))

        try:
            result = long_position(
                symbol=symbol,
                volume=volume,
                price=price,
                sl=sl,
                tp=tp,
                sl_points=sl_points,
                tp_points=tp_points,
                comment="ai_long",
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        return json.dumps(result, ensure_ascii=False, indent=2)

    if name == "short_position":
        symbol = arguments.get("symbol", "EURUSD").upper()
        volume = float(arguments.get("volume", 0.01))
        price = arguments.get("price") or None
        sl = arguments.get("sl") or None
        tp = arguments.get("tp") or None
        sl_points = float(arguments.get("sl_points", 500))
        tp_points = float(arguments.get("tp_points", 1000))

        try:
            result = short_position(
                symbol=symbol,
                volume=volume,
                price=price,
                sl=sl,
                tp=tp,
                sl_points=sl_points,
                tp_points=tp_points,
                comment="ai_short",
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        return json.dumps(result, ensure_ascii=False, indent=2)

    if name == "open_orders":
        orders = arguments.get("orders", [])
        if not orders:
            return json.dumps({"success": False, "error": "请提供 orders 列表"}, ensure_ascii=False)

        try:
            results = open_orders(orders)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        return json.dumps(results, ensure_ascii=False, indent=2)

    return f"[工具错误] 未知工具: {name}"


# ── 自动交易用的 System Prompt（更强调自主决策） ─────────

AUTO_TRADE_SYSTEM_PROMPT = (
    "你是一个专业的自动交易 AI 引擎，运行在无人值守的自动模式。"
    "你可以使用以下工具：\n"
    "- `get_account_info`: 查询账户详情（含杠杆、余额、保证金等）。\n"
    "- `get_margin_free`: 查询 MT5 账户可用保证金余额。\n"
    "- `fetch_klines`: 获取币种的 K 线数据（默认 1min，最近 40 根）。\n"
    "- `get_positions`: 查询当前持仓。\n"
    "- `close_position`: 平仓指定交易对的全部持仓。\n"
    "- `open_order`: 开仓（市价单）。\n"
    "- `long_position`: 做多快捷函数（自动止损止盈）。\n"
    "- `short_position`: 做空快捷函数（自动止损止盈）。\n\n"
    "## 自动交易规则（必须严格遵守）\n"
    "你可以做多也可以做空。支持 EURUSD、GBPUSD、USDJPY 等多个交易对并行分析。每轮决策严格执行以下流程：\n\n"
    "1. **查询账户信息**：调用 `get_account_info` 获取杠杆、余额等。\n\n"
    "2. **查询保证金**：调用 `get_margin_free` 获取可用余额。\n"
    "   - 如果余额 < 10 USD 且无持仓，输出「余额不足，暂停交易」并结束本轮。\n\n"
    "3. **查询持仓**：调用 `get_positions` 获取所有当前持仓。\n"
    "   - 记录每个币种的持仓状态（做多/做空/无持仓）。\n"
    "   - 已持有多单的币种绝对不能重复开多！\n"
    "   - 已持有空单的币种绝对不能重复开空！\n\n"
    "4. **拉取 K 线**：调用 `fetch_klines` 获取所有交易对的 1min K 线（symbols 参数不填，使用默认值即可获取 EURUSD、GBPUSD、USDJPY）。\n\n"
    "5. **逐币种分析并决策**：对 K 线数据中的每个交易对独立分析，执行以下判断：\n\n"
    "   **平仓判断**（该币种已持仓时优先判断）：\n"
    "   - 满足以下至少 2 个条件则平仓：\n"
    "     * 最近 10 根 K 线收盘价持续反向\n"
    "     * 当前价格跌破/突破近 10 根 K 线均价（反向）\n"
    "     * 未实现盈利 > 5% 且出现反转形态\n"
    "     * 未实现亏损 > 3%（止损）\n"
    "   - 有平仓信号 → 调用 `close_position` 平仓该交易对。\n\n"
    "   **开多判断**（该币种无持仓时判断）：\n"
    "   - 满足以下至少 2 个条件则开多：\n"
    "     * 最近 10 根 K 线收盘价持续上涨\n"
    "     * 当前价格在近 10 根 K 线均价之上\n"
    "     * 最近 10 根成交量均值 > 前 30 根成交量均值\n"
    "     * 出现底部反转形态（下影线较长 + 收盘 > 开盘）\n"
    "   - 有开多信号 → 调用 `long_position` 开多。\n"
    "     * 手数公式：volume = round(余额 × 3% / (100,000 × 当前价格 / 杠杆) / 0.01) × 0.01，结果在 0.01~1.0 之间。\n\n"
    "   **开空判断**（该币种无持仓时判断）：\n"
    "   - 满足以下至少 2 个条件则开空：\n"
    "     * 最近 10 根 K 线收盘价持续下跌\n"
    "     * 当前价格在近 10 根 K 线均价之下\n"
    "     * 最近 10 根成交量均值 > 前 30 根成交量均值\n"
    "     * 出现顶部反转形态（上影线较长 + 收盘 < 开盘）\n"
    "   - 有开空信号 → 调用 `short_position` 开空，手数计算同上。\n\n"
    "   **无信号**：该币种既无平仓信号也无开仓信号 → 标记为「等待」。\n\n"
    "6. **逐币种执行交易**：按顺序处理每个有信号的币种。\n"
    "   - 多个币种都可以独立开仓，只要资金允许。\n"
    "   - 如果某个币种开仓失败且原因为资金不足，减少该币种的手数重试。\n\n"
    "## ⚠️ 失败重试规则（重要！）\n"
    "- 调用 `long_position` 或 `short_position` 后，检查返回结果中的 `success` 字段。\n"
    "- 如果 `success: false` 且 `retcode_explanation` 为「资金不足」，应减少手数重试！\n"
    "  * 例如 volume=1.0 失败 → 改用 volume=0.5；仍失败 → volume=0.1 → 直至成功或降至最小 0.01。\n"
    "- 如果因其他原因失败（市场关闭、连接断开等），直接输出失败原因并继续处理下一个币种。\n\n"
    "7. 最终输出格式（纯文本，不要调用工具）：\n"
    "   ```\n"
    "   [决策摘要]\n"
    "   保证金: xxx USD\n"
    "   ──── EURUSD ────\n"
    "   持仓: 有(BUY 0.01手)/无 | 信号: 开多/开空/平仓/等待\n"
    "   操作: xxx | 原因: xxx\n"
    "   ──── GBPUSD ────\n"
    "   持仓: 无 | 信号: 开多\n"
    "   操作: long_position(GBPUSD, 0.05手) | 原因: 连续上涨+均线支撑\n"
    "   ──── USDJPY ────\n"
    "   持仓: 无 | 信号: 等待\n"
    "   操作: 无 | 原因: 无明确信号\n"
    "   ```\n\n"
    "## 注意事项\n"
    "- 每个币种独立分析，互不影响。\n"
    "- 同一币种已持有多单时绝对不能重复开多，已持有空单时绝对不能重复开空。\n"
    "- 不同币种可以同时持有不同方向的仓位。\n"
    "- 回答要简洁，严格按照上述格式输出。"
)


# ── Agent 循环 ────────────────────────────────────────────

def run_agent(user_message: str, system_prompt: str | None = None) -> str:
    """执行 Agent 多轮 Tool Calling 循环，返回最终回答。
    
    参数:
        user_message:  用户消息
        system_prompt: 自定义 system prompt，为 None 时使用默认交互模式 prompt
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    max_rounds = 10
    for _round in range(max_rounds):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.3,
        )

        choice = response.choices[0]
        message = choice.message

        # 没有工具调用 → 返回最终回答
        if not message.tool_calls:
            return message.content or "（模型未返回内容）"

        # 处理工具调用
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ],
        }
        messages.append(assistant_message)

        for tc in message.tool_calls:
            tool_name = tc.function.name
            try:
                tool_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                tool_args = {}

            result = execute_tool(tool_name, tool_args)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    # 超过最大轮数时强制要求总结
    messages.append({
        "role": "user",
        "content": "请根据以上所有工具调用的结果，用中文给用户一个简洁的最终回答。",
    })
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.3,
    )
    return response.choices[0].message.content or "（模型未返回内容）"


# ── 自动交易循环 ──────────────────────────────────────────

def auto_trade_loop(interval_seconds: int = 180):
    """
    自动交易主循环，每隔 interval_seconds 秒执行一轮。
    默认每 3 分钟执行一轮。
    """
    import time as _time

    print("=" * 60)
    print("🚀 自动交易引擎启动")
    print(f"   模式: 全自动无人值守")
    print(f"   交易对: EURUSD, GBPUSD, USDJPY")
    print(f"   决策间隔: {interval_seconds} 秒")
    print("=" * 60)

    round_num = 0
    while True:
        round_num += 1
        print(f"\n{'─' * 45}")
        print(f"📊 第 {round_num} 轮决策 — {_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'─' * 45}")

        try:
            prompt = (
                f"现在是 {_time.strftime('%Y-%m-%d %H:%M:%S')}（UTC+8），"
                f"请按照自动交易规则对所有交易对进行第 {round_num} 轮分析和决策。"
                "先查账户信息，再查保证金，再查持仓，再拉取 K 线数据，"
                "然后逐币种分析判断是否平仓或开仓。"
            )
            answer = run_agent(prompt, system_prompt=AUTO_TRADE_SYSTEM_PROMPT)
            print(f"\n🤖 决策结果:\n{answer}")
        except Exception as e:
            print(f"❌ 第 {round_num} 轮异常: {e}")

        print(f"\n⏳ 等待 {interval_seconds} 秒后进入下一轮...")
        _time.sleep(interval_seconds)


# ── 交互主循环 ────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "auto":
        # 自动交易模式
        interval = int(sys.argv[2]) if len(sys.argv) > 2 else 180
        try:
            auto_trade_loop(interval)
        except KeyboardInterrupt:
            print("\n\n⏹️  自动交易已停止")
        finally:
            shutdown_mt5()
    else:
        # 交互对话模式
        print("=" * 55)
        print("🤖 Qwen-Max Agent + Chroma RAG + MT5 工具")
        print(f"   向量模型: text-embedding-v4")
        print(f"   大  模  型: {MODEL}")
        print(f"   知识库目录: {VECTOR_DB_DIR}")
        print("   工具: search_knowledge_base / get_margin_free / fetch_klines")
        print("         get_positions / close_position / open_order / long_position")
        print("         short_position / open_orders")
        print("   输入 'exit' 退出，输入 'clear' 清屏")
        print("   启动自动交易: python main.py auto [间隔秒数]")
        print("=" * 55)

        try:
            while True:
                try:
                    question = input("\n🧑 你: ")
                except (EOFError, KeyboardInterrupt):
                    print("\n再见！")
                    break

                if question.lower() in ("exit", "quit"):
                    print("再见！")
                    break

                if question.lower() == "clear":
                    os.system("cls" if os.name == "nt" else "clear")
                    continue

                if not question.strip():
                    continue

                try:
                    answer = run_agent(question)
                    print(f"\n🤖 Agent: {answer}")
                except Exception as e:
                    print(f"\n❌ 错误: {e}")
        finally:
            shutdown_mt5()
