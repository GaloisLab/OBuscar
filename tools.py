"""MetaTrader 5 交易工具模块（惰性初始化）。"""

from datetime import datetime, timezone

import MetaTrader5 as mt5
import dotenv
import pandas as pd
import os

dotenv.load_dotenv()

_mt5_initialized: bool = False


def _ensure_mt5() -> None:
    """确保 MT5 已初始化并登录（惰性，仅首次调用时连接）。"""
    global _mt5_initialized

    if _mt5_initialized:
        return

    account = int(os.getenv("MT5_ACCOUNT", "0"))
    password = os.getenv("MT5_PASSWORD", "")
    server = os.getenv("MT5_SERVER", "")

    if not account or not password or not server:
        raise RuntimeError("请在 .env 中配置 MT5_ACCOUNT / MT5_PASSWORD / MT5_SERVER")

    if not mt5.initialize():
        raise ConnectionError(f"MT5 初始化失败，错误代码: {mt5.last_error()}")

    authorized = mt5.login(account, password=password, server=server)
    if not authorized:
        mt5.shutdown()
        raise PermissionError(f"MT5 登录失败，错误代码: {mt5.last_error()}")

    _mt5_initialized = True


def get_margin_free() -> float:
    """获取当前账户可用保证金余额。"""
    _ensure_mt5()

    account_info = mt5.account_info()
    if account_info is None:
        raise RuntimeError(f"无法获取账户信息，错误代码: {mt5.last_error()}")

    return account_info.margin_free


def get_account_info() -> dict:
    """
    获取 MT5 账户详细信息，包括杠杆、余额、保证金等。

    返回:
        字典，包含 leverage / balance / margin_free / margin / currency / company 等字段
    """
    _ensure_mt5()

    acc = mt5.account_info()
    if acc is None:
        raise RuntimeError(f"无法获取账户信息，错误代码: {mt5.last_error()}")

    return {
        "login": acc.login,
        "company": acc.company,
        "currency": acc.currency,
        "leverage": acc.leverage,
        "balance": acc.balance,
        "margin_free": acc.margin_free,
        "margin": acc.margin,
        "margin_level": acc.margin_level,
    }


def get_klines_df(
    symbols: list[str] | None = None,
    timeframe: int = mt5.TIMEFRAME_M1,
    count: int = 40,
) -> pd.DataFrame:
    """
    获取多个币种的 K 线数据，整理成统一的 DataFrame。

    参数:
        symbols:  币种列表，默认为 ["EURUSD", "GBPUSD", "USDJPY"]
        timeframe: MT5 时间框架，默认 TIMEFRAME_M1（1 分钟）
        count:     每个币种拉取的 K 线数量，默认 20

    返回:
        DataFrame，包含 time / symbol / open / high / low / close / tick_volume / spread 列
    """
    _ensure_mt5()

    if symbols is None:
        symbols = ["EURUSD", "GBPUSD", "USDJPY"]

    all_rows: list[dict] = []

    for symbol in symbols:
        # 确保该交易对在市场报价中可见
        mt5.symbol_select(symbol, True)

        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            # 回退：尝试使用 copy_rates_from
            now = datetime.now(timezone.utc)
            rates = mt5.copy_rates_from(symbol, timeframe, now, count)

        if rates is None or len(rates) == 0:
            print(f"  ⚠️ 无法获取 {symbol} 的 K 线数据，跳过")
            continue

        for row in rates:
            all_rows.append({
                "time": datetime.fromtimestamp(row["time"], tz=timezone.utc),
                "symbol": symbol,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "tick_volume": int(row["tick_volume"]),
                "spread": int(row["spread"]),
            })

    if not all_rows:
        raise RuntimeError("未能获取任何币种的 K 线数据")

    df = pd.DataFrame(all_rows)
    df.sort_values(["symbol", "time"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_positions(symbol: str | None = None) -> list[dict]:
    """
    查询当前持仓。

    参数:
        symbol: 交易对符号（如 "EURUSD"），为 None 时返回所有持仓

    返回:
        持仓列表，每项包含 symbol / ticket / type / volume / price_open / sl / tp / profit / comment
    """
    _ensure_mt5()

    if symbol:
        positions = mt5.positions_get(symbol=symbol)
    else:
        positions = mt5.positions_get()

    if positions is None:
        return []

    result = []
    for pos in positions:
        # pos.type: 0=BUY, 1=SELL
        type_str = "BUY" if pos.type == 0 else "SELL"
        result.append({
            "ticket": pos.ticket,
            "symbol": pos.symbol,
            "type": type_str,
            "volume": float(pos.volume),
            "price_open": float(pos.price_open),
            "price_current": float(pos.price_current),
            "sl": float(pos.sl) if pos.sl else 0.0,
            "tp": float(pos.tp) if pos.tp else 0.0,
            "profit": float(pos.profit),
            "comment": pos.comment,
        })

    return result


def close_position(symbol: str) -> dict:
    """
    平仓指定交易对的全部持仓。

    参数:
        symbol: 交易对符号（如 "EURUSD"）

    返回:
        平仓结果字典: success / symbol / closed_count / details
    """
    _ensure_mt5()

    positions = mt5.positions_get(symbol=symbol)
    if not positions:
        return {
            "success": True,
            "symbol": symbol,
            "closed_count": 0,
            "total_positions": 0,
            "message": f"{symbol} 当前无持仓，无需平仓",
        }

    # 缓存 tick 和 symbol_info，避免循环中重复请求
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return {
            "success": False,
            "symbol": symbol,
            "closed_count": 0,
            "total_positions": len(positions),
            "message": f"无法获取 {symbol} 的实时报价，平仓失败",
        }

    sym_info = mt5.symbol_info(symbol)
    if sym_info is None:
        return {
            "success": False,
            "symbol": symbol,
            "closed_count": 0,
            "total_positions": len(positions),
            "message": f"无法获取 {symbol} 的交易品种信息，平仓失败",
        }

    filling_close = _select_filling_mode(sym_info.filling_mode)

    # MT5 常见返回码中文说明
    retcode_messages = {
        mt5.TRADE_RETCODE_DONE:         "交易成功",
        mt5.TRADE_RETCODE_DONE_PARTIAL: "部分成交",
        mt5.TRADE_RETCODE_NO_MONEY:     "资金不足",
        mt5.TRADE_RETCODE_INVALID_VOLUME: "手数无效",
        mt5.TRADE_RETCODE_MARKET_CLOSED:  "市场已关闭",
        mt5.TRADE_RETCODE_CONNECTION:     "连接断开",
        mt5.TRADE_RETCODE_PRICE_CHANGED:  "价格已变动，请增大 deviation 重试",
        mt5.TRADE_RETCODE_TIMEOUT:        "请求超时",
        mt5.TRADE_RETCODE_REQUOTE:        "重新报价",
        mt5.TRADE_RETCODE_TRADE_DISABLED: "该交易对禁止交易",
    }

    details: list[dict] = []
    closed_count = 0
    failed_count = 0

    for pos in positions:
        # 根据持仓方向决定平仓订单类型和价格
        if pos.type == 0:  # BUY → 平仓用 SELL
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
        else:  # SELL → 平仓用 BUY
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(pos.volume),
            "type": order_type,
            "position": pos.ticket,
            "price": price,
            "deviation": 50,  # 扩大到 50 点，提高成交概率
            "magic": 0,
            "comment": "ai_close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_close,
        }

        result = mt5.order_send(request)

        # 平仓后立即查询该持仓是否已平（通过 ticket 查不到即为已平）
        remaining = mt5.positions_get(ticket=pos.ticket)
        is_closed = remaining is None or len(remaining) == 0

        retcode_explanation = retcode_messages.get(
            result.retcode, f"未知错误码({result.retcode})"
        )

        if result.retcode == mt5.TRADE_RETCODE_DONE or is_closed:
            closed_count += 1
            details.append({
                "ticket": pos.ticket,
                "volume": float(pos.volume),
                "price": round(price, 5),
                "status": "closed",
                "retcode": result.retcode,
                "retcode_explanation": retcode_explanation,
            })
        else:
            failed_count += 1
            details.append({
                "ticket": pos.ticket,
                "volume": float(pos.volume),
                "price": round(price, 5),
                "status": "failed",
                "retcode": result.retcode,
                "retcode_explanation": retcode_explanation,
                "mt5_comment": result.comment,
            })

    all_success = failed_count == 0
    return {
        "success": all_success,
        "symbol": symbol,
        "closed_count": closed_count,
        "failed_count": failed_count,
        "total_positions": len(positions),
        "details": details,
        "message": (
            f"{'✅' if all_success else '⚠️'} {symbol} 平仓完成："
            f"成功 {closed_count}/{len(positions)} 笔"
            + (f"，失败 {failed_count} 笔" if failed_count > 0 else "")
        ),
    }


def open_order(
    symbol: str,
    order_type: str,
    volume: float,
    price: float | None = None,
    sl: float | None = None,
    tp: float | None = None,
    comment: str = "ai_open",
) -> dict:
    """
    开仓（市价单）。

    参数:
        symbol:     交易对符号（如 "EURUSD"）
        order_type: 订单方向，"BUY" 或 "SELL"
        volume:     交易手数
        price:      价格（None 时自动取当前市价）
        sl:          止损价（可选）
        tp:          止盈价（可选）
        comment:     订单备注

    返回:
        开仓结果字典: success / ticket / symbol / type / volume / price / sl / tp / message
    """
    _ensure_mt5()

    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        raise ValueError(f"交易对 {symbol} 不存在")

    tick = mt5.symbol_info_tick(symbol)

    order_type_upper = order_type.upper()
    if order_type_upper == "BUY":
        mt5_order_type = mt5.ORDER_TYPE_BUY
        default_price = tick.ask
    elif order_type_upper == "SELL":
        mt5_order_type = mt5.ORDER_TYPE_SELL
        default_price = tick.bid
    else:
        raise ValueError(f"order_type 必须是 'BUY' 或 'SELL'，收到: {order_type}")

    if price is None:
        price = default_price

    # 确保 volume 符合最小手数步长
    volume_step = symbol_info.volume_step
    volume = round(volume / volume_step) * volume_step
    volume = max(symbol_info.volume_min, min(volume, symbol_info.volume_max))

    # 根据交易品种支持的填充模式动态选择
    filling_mode = _select_filling_mode(symbol_info.filling_mode)

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": volume,
        "type": mt5_order_type,
        "price": price,
        "sl": sl or 0.0,
        "tp": tp or 0.0,
        "deviation": 20,
        "magic": 0,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }

    # 开仓前查询余额，方便对比
    margin_before = mt5.account_info().margin_free if mt5.account_info() else 0.0

    result = mt5.order_send(request)

    # 开仓后查询余额
    margin_after = mt5.account_info().margin_free if mt5.account_info() else 0.0

    # MT5 常见返回码中文说明
    retcode_messages = {
        mt5.TRADE_RETCODE_DONE:         "交易成功",
        mt5.TRADE_RETCODE_DONE_PARTIAL: "部分成交",
        mt5.TRADE_RETCODE_NO_MONEY:     "资金不足",
        mt5.TRADE_RETCODE_INVALID_VOLUME: "手数无效",
        mt5.TRADE_RETCODE_MARKET_CLOSED:  "市场已关闭",
        mt5.TRADE_RETCODE_CONNECTION:     "连接断开",
        mt5.TRADE_RETCODE_PRICE_CHANGED:  "价格已变动",
        mt5.TRADE_RETCODE_TIMEOUT:        "请求超时",
        mt5.TRADE_RETCODE_REQUOTE:        "重新报价",
        mt5.TRADE_RETCODE_TRADE_DISABLED: "该交易对禁止交易",
    }
    retcode_explanation = retcode_messages.get(
        result.retcode, f"未知错误码({result.retcode})"
    )

    if result.retcode == mt5.TRADE_RETCODE_DONE:
        # 成功开仓
        return {
            "success": True,
            "status": "已成交",
            "ticket": result.order,
            "symbol": symbol,
            "type": order_type_upper,
            "volume": volume,
            "price": result.price,
            "sl": sl,
            "tp": tp,
            "commission": float(result.commission) if hasattr(result, 'commission') and result.commission else 0.0,
            "retcode": result.retcode,
            "retcode_explanation": retcode_explanation,
            "margin_before": round(margin_before, 2),
            "margin_after": round(margin_after, 2),
            "message": (
                f"✅ 成功开{ '多' if order_type_upper == 'BUY' else '空' } {symbol}，"
                f"订单号 {result.order}，{volume} 手 @ {result.price}。"
                f"开仓前保证金: {margin_before:.2f} USD，"
                f"开仓后保证金: {margin_after:.2f} USD。"
                f"持仓已建立，请密切关注价格走势。"
            ),
        }
    else:
        # 开仓失败 — 根据错误码给出清晰的失败原因
        failure_reasons = {
            mt5.TRADE_RETCODE_NO_MONEY:       "保证金不足，建议减少手数或充值",
            mt5.TRADE_RETCODE_INVALID_VOLUME: f"手数 {volume} 不合法，请调整为 {symbol_info.volume_min}~{symbol_info.volume_max} 之间的值",
            mt5.TRADE_RETCODE_MARKET_CLOSED:  "当前市场已休市，请在交易时段再试",
            mt5.TRADE_RETCODE_CONNECTION:     "MT5 连接异常，请检查网络或重新登录",
            mt5.TRADE_RETCODE_PRICE_CHANGED:  "价格已快速变动，建议稍后重试",
            mt5.TRADE_RETCODE_TRADE_DISABLED: f"交易对 {symbol} 当前禁止交易",
        }
        advice = failure_reasons.get(
            result.retcode,
            f"错误码 {result.retcode}，原因: {result.comment}",
        )

        return {
            "success": False,
            "status": "失败",
            "symbol": symbol,
            "type": order_type_upper,
            "volume": volume,
            "requested_price": round(price, 5),
            "retcode": result.retcode,
            "retcode_explanation": retcode_explanation,
            "mt5_comment": result.comment,
            "margin_before": round(margin_before, 2),
            "message": (
                f"❌ 开仓失败！{retcode_explanation}。{advice}"
            ),
            "advice": advice,
        }


def _select_filling_mode(filling_mode_mask: int) -> int:
    """
    根据 symbol_info.filling_mode 位掩码选择最佳填充模式。

    优先级: ORDER_FILLING_FOK > ORDER_FILLING_IOC > ORDER_FILLING_RETURN
    如果都不支持，回退到 ORDER_FILLING_RETURN
    """
    # MT5 Python API 中未暴露 SYMBOL_FILLING_* 常量，使用原始位掩码值
    # SYMBOL_FILLING_FOK = 1, SYMBOL_FILLING_IOC = 2
    if filling_mode_mask & 1:  # FOK
        return mt5.ORDER_FILLING_FOK
    elif filling_mode_mask & 2:  # IOC
        return mt5.ORDER_FILLING_IOC
    else:
        return mt5.ORDER_FILLING_RETURN


def _get_default_sl_tp(
    symbol: str,
    order_type: str,
    price: float,
    sl_points: float = 500,
    tp_points: float = 1000,
) -> tuple[float, float]:
    """
    根据当前报价和方向自动计算止损/止盈价位。

    做多: sl = price - sl_points * point, tp = price + tp_points * point
    做空: sl = price + sl_points * point, tp = price - tp_points * point
    """
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        raise ValueError(f"交易对 {symbol} 不存在")

    point = symbol_info.point  # 1 point（EURUSD 通常为 0.00001）
    order_type_upper = order_type.upper()

    if order_type_upper == "BUY":
        sl = round(price - sl_points * point, symbol_info.digits)
        tp = round(price + tp_points * point, symbol_info.digits)
    else:
        sl = round(price + sl_points * point, symbol_info.digits)
        tp = round(price - tp_points * point, symbol_info.digits)

    return sl, tp


def long_position(
    symbol: str,
    volume: float,
    price: float | None = None,
    sl: float | None = None,
    tp: float | None = None,
    sl_points: float = 500,
    tp_points: float = 1000,
    comment: str = "ai_long",
) -> dict:
    """
    做多快捷函数（市价买入）。
    ⚠️ 建议始终提供 sl/tp，未指定时自动按点数计算。

    参数:
        symbol:     交易对符号（如 "EURUSD"）
        volume:     交易手数
        price:      价格（None 时自动取当前市价）
        sl:          止损价（None 时自动按 sl_points 计算）
        tp:          止盈价（None 时自动按 tp_points 计算）
        sl_points:  止损点数（默认 500，即 50 个大点），仅在 sl 为 None 时生效
        tp_points:  止盈点数（默认 1000，即 100 个大点），仅在 tp 为 None 时生效
        comment:     订单备注

    返回:
        开仓结果字典，格式同 open_order()
    """
    _ensure_mt5()

    # 先获取当前报价，用于自动计算 sl/tp
    if price is None or sl is None or tp is None:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise ValueError(f"无法获取 {symbol} 的报价")

        if price is None:
            price = tick.ask

        if sl is None or tp is None:
            auto_sl, auto_tp = _get_default_sl_tp(
                symbol, "BUY", price, sl_points, tp_points
            )
            if sl is None:
                sl = auto_sl
            if tp is None:
                tp = auto_tp

    return open_order(
        symbol=symbol,
        order_type="BUY",
        volume=volume,
        price=price,
        sl=sl,
        tp=tp,
        comment=comment,
    )


def short_position(
    symbol: str,
    volume: float,
    price: float | None = None,
    sl: float | None = None,
    tp: float | None = None,
    sl_points: float = 500,
    tp_points: float = 1000,
    comment: str = "ai_short",
) -> dict:
    """
    做空快捷函数（市价卖出）。
    ⚠️ 建议始终提供 sl/tp，未指定时自动按点数计算。

    参数:
        symbol:     交易对符号（如 "EURUSD"）
        volume:     交易手数
        price:      价格（None 时自动取当前市价）
        sl:          止损价（None 时自动按 sl_points 计算）
        tp:          止盈价（None 时自动按 tp_points 计算）
        sl_points:  止损点数（默认 500，即 50 个大点），仅在 sl 为 None 时生效
        tp_points:  止盈点数（默认 1000，即 100 个大点），仅在 tp 为 None 时生效
        comment:     订单备注

    返回:
        开仓结果字典，格式同 open_order()
    """
    _ensure_mt5()

    # 先获取当前报价，用于自动计算 sl/tp
    if price is None or sl is None or tp is None:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise ValueError(f"无法获取 {symbol} 的报价")

        if price is None:
            price = tick.bid

        if sl is None or tp is None:
            auto_sl, auto_tp = _get_default_sl_tp(
                symbol, "SELL", price, sl_points, tp_points
            )
            if sl is None:
                sl = auto_sl
            if tp is None:
                tp = auto_tp

    return open_order(
        symbol=symbol,
        order_type="SELL",
        volume=volume,
        price=price,
        sl=sl,
        tp=tp,
        comment=comment,
    )


def open_orders(orders: list[dict]) -> list[dict]:
    """
    多币种批量开仓（支持同时做多/做空多个交易对）。

    参数:
        orders: 订单列表，每项为 dict，包含以下键：
            - symbol     (str, 必填) 交易对符号
            - order_type (str, 必填) "BUY" 或 "SELL"
            - volume     (float, 必填) 交易手数
            - price      (float, 可选) 开仓价格
            - sl         (float, 可选) 止损价
            - tp         (float, 可选) 止盈价
            - comment    (str, 可选) 订单备注，默认 "ai_batch"

    返回:
        每个订单的开仓结果列表，格式同 open_order()
    """
    results: list[dict] = []
    for order in orders:
        symbol = order["symbol"]
        order_type = order["order_type"]
        volume = order["volume"]
        price = order.get("price", None)
        sl = order.get("sl", None)
        tp = order.get("tp", None)
        comment = order.get("comment", "ai_batch")

        result = open_order(
            symbol=symbol,
            order_type=order_type,
            volume=volume,
            price=price,
            sl=sl,
            tp=tp,
            comment=comment,
        )
        results.append(result)

    return results


def shutdown_mt5() -> None:
    """手动关闭 MT5 连接。"""
    global _mt5_initialized
    mt5.shutdown()
    _mt5_initialized = False