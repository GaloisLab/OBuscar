# 🚀 OBuscar - AI 自动外汇交易引擎

基于 **Qwen-Max 大模型** + **Chroma RAG 知识库** + **MetaTrader 5** 的智能外汇自动交易系统。支持多币种并行分析、全自动无人值守交易和交互式对话。

---

## ✨ 核心功能

| 功能 | 说明 |
|------|------|
| 🤖 **AI 决策引擎** | 基于 Qwen-Max 大模型，通过 Tool Calling 自主分析行情并执行交易 |
| 📚 **RAG 知识库** | Chroma 向量数据库 + DashScope Embedding，存储交易策略与专业知识 |
| 📊 **多币种分析** | 同时分析 EURUSD、GBPUSD、USDJPY 等多个交易对，独立判断 |
| 🔄 **全自动交易** | 支持无人值守模式，定时循环决策并自动开仓/平仓 |
| 💬 **交互式对话** | 支持命令行交互，可查询账户、持仓、行情，手动开仓/平仓 |
| 📈 **技术分析** | 基于 1 分钟 K 线的趋势判断、均线对比、成交量分析、反转形态识别 |
| 🛡️ **风控机制** | 自动止损止盈、手数自动计算、资金不足重试、持仓方向锁定 |

---

## 📁 项目结构

```
OBuscar/
├── main.py               # 主程序：Agent 循环、工具定义、System Prompt
├── tools.py              # MT5 交易工具模块（开仓/平仓/查询等）
├── build_index.py        # 知识库构建脚本（Markdown → Chroma）
├── .env                  # 环境变量配置（API Key + MT5 账号）
├── .gitignore
├── knowledge/            # 知识库 Markdown 源文件
│   └── Traders.md        # 交易员策略/知识文档
└── vector_db/            # Chroma 向量数据库（自动生成）
```

---

## 🔧 环境配置

### 1. 依赖安装

```bash
pip install -r requirements.txt
```

主要依赖：

| 包名 | 用途 |
|------|------|
| `openai` | 调用 DashScope Qwen-Max API |
| `langchain-chroma` | Chroma 向量数据库 |
| `langchain-community` | DashScope Embedding 集成 |
| `MetaTrader5` | MT5 交易 API |
| `pandas` | K 线数据处理 |
| `python-dotenv` | 环境变量管理 |

> 如果 `MetaTrader5` 安装失败，请从 [MetaQuotes 官网](https://www.metatrader5.com/zh/terminal/help/api/python_installation) 下载对应版本。

### 2. `.env` 配置

```env
# 阿里云 DashScope API Key（用于 Qwen-Max 和 Embedding）
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx

# MetaTrader 5 账户配置
MT5_ACCOUNT=12345678
MT5_PASSWORD=your_password
MT5_SERVER=BrokerServerName
```

> 请确保 MT5 客户端已安装并登录过对应账户，且交易品种在市场报价中可见。

### 3. 构建知识库

将交易策略、技术分析、风控规则等 Markdown 文件放入 `knowledge/` 目录，然后运行：

```bash
python build_index.py
```

示例 `knowledge/Traders.md`：

```markdown
你是一个拥有多年经验的专业外汇交易员
你的交易方式比较激进，常常采用中高频来进行交易
```

可根据需要添加更多 Markdown 文档。

---

## 🚀 使用方法

### 交互对话模式

```bash
python main.py
```

启动后可进行以下操作：

```
🧑 你: 查询我的账户信息
🧑 你: 查看持仓
🧑 你: EURUSD 行情怎么样？
🧑 你: 帮我做多 0.1 手 EURUSD
🧑 你: 平仓 EURUSD
🧑 你: exit   # 退出
```

### 全自动交易模式

```bash
# 默认每 3 分钟执行一轮决策
python main.py auto

# 自定义决策间隔（秒），例如每 60 秒一轮
python main.py auto 60
```

自动模式下的决策流程：

```
┌─────────────────────────────────────┐
│ 1. 查询账户信息（杠杆、余额）       │
│ 2. 查询可用保证金                   │
│ 3. 查询所有当前持仓                 │
│ 4. 拉取多币种 1min K 线（40 根）    │
│ 5. 逐币种分析：                     │
│    ├─ 已持仓 → 判断平仓信号         │
│    └─ 无持仓 → 判断开多/开空信号    │
│ 6. 执行交易（含失败重试）           │
│ 7. 输出决策摘要                     │
└─────────────────────────────────────┘
```

按 `Ctrl+C` 停止自动交易，程序会安全退出并断开 MT5 连接。

---

## 🛠️ 可用工具一览

| 工具 | 功能 | 适用场景 |
|------|------|----------|
| `get_account_info` | 查询账户详情（杠杆、余额） | 开仓前计算手数 |
| `get_margin_free` | 查询可用保证金 | 判断资金是否充足 |
| `fetch_klines` | 获取多币种 1min K 线 | 技术分析 |
| `get_positions` | 查询当前持仓 | 确认持仓状态 |
| `close_position` | 平仓指定交易对 | 止损/止盈/手动平仓 |
| `open_order` | 市价开仓 | 手动交易 |
| `long_position` | 做多快捷函数 | AI 自动开多（含自动止损止盈） |
| `short_position` | 做空快捷函数 | AI 自动开空（含自动止损止盈） |
| `open_orders` | 批量开仓 | 多币种同时开仓 |
| `search_knowledge_base` | RAG 知识库搜索 | 查询交易策略/风控规则 |

---

## 🧠 技术架构

```
┌──────────────┐     ┌─────────────────┐     ┌──────────────┐
│  Qwen-Max    │────▶│  Tool Calling   │────▶│  MT5 API     │
│  (DashScope) │     │  (Function Call) │     │  (交易执行)   │
└──────────────┘     └─────────────────┘     └──────────────┘
        │                      │
        ▼                      ▼
┌──────────────┐     ┌─────────────────┐
│ Chroma RAG   │     │  Python Agent   │
│ (知识库检索)  │     │  (多轮循环)      │
└──────────────┘     └─────────────────┘
```

- **LLM**: Qwen-Max（通过 DashScope OpenAI 兼容接口）
- **Embedding**: DashScope text-embedding-v4
- **向量数据库**: Chroma（本地持久化存储）
- **交易平台**: MetaTrader 5
- **Agent 循环**: 最多 10 轮工具调用，自动总结

---

## 📋 自动交易决策规则

### 平仓条件（至少满足 2 项）
- 最近 10 根 K 线收盘价持续反向
- 当前价格跌破/突破近 10 根 K 线均价（反向）
- 未实现盈利 > 5% 且出现反转形态
- 未实现亏损 > 3%（止损）

### 开多条件（至少满足 2 项）
- 最近 10 根 K 线收盘价持续上涨
- 当前价格在近 10 根 K 线均价之上
- 最近 10 根成交量均值 > 前 30 根成交量均值
- 底部反转形态（下影线较长 + 收盘 > 开盘）

### 开空条件（至少满足 2 项）
- 最近 10 根 K 线收盘价持续下跌
- 当前价格在近 10 根 K 线均价之下
- 最近 10 根成交量均值 > 前 30 根成交量均值
- 顶部反转形态（上影线较长 + 收盘 < 开盘）

### 手数自动计算
```
手数 = 余额 × 3% / (100,000 × 当前价格 / 杠杆)
（结果取 0.01 的整数倍，上限 1.0 手）
```

---

## ⚠️ 注意事项

1. **实盘风险**：开仓/平仓操作为实盘交易，不可逆，请在模拟账户充分测试后再接入真实账户
2. **MT5 连接**：自动交易运行期间请保持 MT5 客户端运行或使用已登录状态
3. **K 线数据**：每轮拉取 40 根 1 分钟 K 线，建议决策间隔 ≥ 60 秒
4. **API 费用**：每次调用 Qwen-Max 和 Embedding 会产生费用，请注意 DashScope 配额
5. **网络要求**：需要稳定的网络连接以访问 MT5 和 DashScope API
6. **杠杆限制**：手数计算依赖杠杆参数，不同品种杠杆可能不同

---

## 📄 License

MIT