"""
Temu 跨境电商选品与上新 Agent - 单文件可运行版

运行方式：
1) pip install -U streamlit openai pandas python-dotenv
2) 设置环境变量：OPENAI_API_KEY=你的_key
   Windows PowerShell: $env:OPENAI_API_KEY="你的_key"
   macOS/Linux: export OPENAI_API_KEY="你的_key"
3) streamlit run app.py

说明：
- 本程序不内置 Temu/Amazon/1688 爬虫，避免未经授权抓取平台数据。
- 数据来源支持：手动粘贴、CSV 导入、或你后续接入自己的合规 API/数据库。
- 没有 API Key 时也能运行基础规则评分；有 API Key 时会启用多 Agent 深度分析。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


# =========================
# 基础配置
# =========================

if load_dotenv:
    load_dotenv()

APP_NAME = "Temu 爆品测试 Agent"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")

RISK_KEYWORDS = [
    "baby", "infant", "child", "children", "kid", "kids", "toy", "toys", "婴儿", "儿童", "玩具",
    "food", "snack", "supplement", "vitamin", "drug", "medicine", "medical", "食品", "药", "保健品", "医疗",
    "knife", "blade", "gun", "weapon", "tactical", "firework", "刀", "枪", "武器", "烟花",
    "battery", "lithium", "magnet", "liquid", "powder", "电池", "锂电", "磁铁", "液体", "粉末",
    "cosmetic", "skincare", "cream", "化妆品", "护肤", "面霜",
]

COMPETITOR_COLUMNS = [
    "source", "title", "price", "rating", "reviews", "sales", "pain_points", "url"
]


# =========================
# 数据结构
# =========================

@dataclass
class ProductInput:
    name: str
    category: str
    target_market: str
    selling_price: float
    supplier_cost: float
    domestic_shipping: float
    international_shipping: float
    platform_fee_rate: float
    ad_cost_rate: float
    return_loss_rate: float
    weight_g: float
    length_cm: float
    width_cm: float
    height_cm: float
    supplier_notes: str = ""
    competitor_notes: str = ""
    existing_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class ScoreResult:
    profit_score: int
    demand_score: int
    competition_score: int
    logistics_score: int
    risk_score: int
    content_score: int
    total_score: int
    unit_profit: float
    margin_rate: float
    breakeven_roas: float
    decision: str
    risk_flags: List[str]


# =========================
# 工具函数
# =========================

def clamp(value: float, low: float = 0, high: float = 100) -> int:
    return int(max(low, min(high, round(value))))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        if isinstance(value, str):
            value = value.replace("$", "").replace("€", "").replace("¥", "").replace(",", "").strip()
        return float(value)
    except Exception:
        return default


def now_text() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def make_report_id(product_name: str) -> str:
    seed = f"{product_name}-{dt.datetime.now().isoformat()}"
    return hashlib.md5(seed.encode("utf-8")).hexdigest()[:8]


def parse_lines_to_competitors(raw_text: str) -> pd.DataFrame:
    """把用户粘贴的竞品文本粗略转成表格。每一行视为一个竞品记录。"""
    rows = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        price_match = re.search(r"(?:price|售价|价格|\$|€|¥)\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)", line, re.I)
        rating_match = re.search(r"(?:rating|评分)\s*[:：]?\s*([0-9]+(?:\.[0-9]+)?)", line, re.I)
        review_match = re.search(r"(?:reviews|评论|评价)\s*[:：]?\s*([0-9,]+)", line, re.I)
        sales_match = re.search(r"(?:sales|销量|已售)\s*[:：]?\s*([0-9,]+)", line, re.I)
        rows.append({
            "source": "manual",
            "title": line[:160],
            "price": safe_float(price_match.group(1)) if price_match else None,
            "rating": safe_float(rating_match.group(1)) if rating_match else None,
            "reviews": safe_float(review_match.group(1)) if review_match else None,
            "sales": safe_float(sales_match.group(1)) if sales_match else None,
            "pain_points": "",
            "url": "",
        })
    return pd.DataFrame(rows, columns=COMPETITOR_COLUMNS)


def normalize_competitor_df(uploaded_file: Any, raw_text: str) -> pd.DataFrame:
    frames = []

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            lower_map = {c: c.lower().strip() for c in df.columns}
            df = df.rename(columns=lower_map)
            for col in COMPETITOR_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[COMPETITOR_COLUMNS]
            frames.append(df)
        except Exception as e:
            st.warning(f"CSV 读取失败：{e}")

    text_df = parse_lines_to_competitors(raw_text)
    if not text_df.empty:
        frames.append(text_df)

    if not frames:
        return pd.DataFrame(columns=COMPETITOR_COLUMNS)

    result = pd.concat(frames, ignore_index=True)
    for col in ["price", "rating", "reviews", "sales"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result = result.drop_duplicates(subset=["title", "url"], keep="first")
    return result


def detect_risks(product: ProductInput) -> List[str]:
    text = f"{product.name} {product.category} {product.supplier_notes} {product.competitor_notes}".lower()
    hits = []
    for kw in RISK_KEYWORDS:
        if kw.lower() in text:
            hits.append(kw)
    unique_hits = sorted(set(hits))
    flags = []
    if unique_hits:
        flags.append("可能涉及平台/物流/合规敏感词：" + "、".join(unique_hits[:12]))
    if product.weight_g > 800:
        flags.append("重量偏高，跨境物流成本和退货损耗风险上升")
    volume_weight_g = product.length_cm * product.width_cm * product.height_cm / 6000 * 1000
    if volume_weight_g > 900:
        flags.append("体积重偏高，海外仓或专线成本需重点核算")
    if product.selling_price < 5:
        flags.append("售价过低，广告和履约成本容错空间小")
    return flags


def score_product(product: ProductInput, competitors: pd.DataFrame) -> ScoreResult:
    fee = product.selling_price * product.platform_fee_rate
    ad_cost = product.selling_price * product.ad_cost_rate
    return_loss = product.selling_price * product.return_loss_rate
    total_cost = product.supplier_cost + product.domestic_shipping + product.international_shipping + fee + ad_cost + return_loss
    unit_profit = product.selling_price - total_cost
    margin_rate = unit_profit / product.selling_price if product.selling_price > 0 else 0
    breakeven_roas = product.selling_price / max(product.selling_price - product.supplier_cost - product.domestic_shipping - product.international_shipping - fee - return_loss, 0.01)

    profit_score = clamp((margin_rate * 100 - 5) * 2.2)

    valid_sales = competitors["sales"].dropna() if not competitors.empty and "sales" in competitors else pd.Series(dtype=float)
    valid_reviews = competitors["reviews"].dropna() if not competitors.empty and "reviews" in competitors else pd.Series(dtype=float)
    valid_rating = competitors["rating"].dropna() if not competitors.empty and "rating" in competitors else pd.Series(dtype=float)
    valid_prices = competitors["price"].dropna() if not competitors.empty and "price" in competitors else pd.Series(dtype=float)

    if len(valid_sales) > 0:
        demand_score = clamp(35 + min(valid_sales.mean() / 50, 45) + min(len(valid_sales) * 4, 20))
    elif len(valid_reviews) > 0:
        demand_score = clamp(30 + min(valid_reviews.mean() / 20, 50) + min(len(valid_reviews) * 3, 20))
    else:
        demand_score = 48

    competition_score = 62
    if len(valid_prices) > 0 and product.selling_price > 0:
        avg_price = float(valid_prices.mean())
        if product.selling_price > avg_price * 1.15:
            competition_score -= 18
        elif product.selling_price < avg_price * 0.92:
            competition_score += 10
    if len(valid_reviews) > 0:
        avg_reviews = float(valid_reviews.mean())
        if avg_reviews > 2000:
            competition_score -= 20
        elif avg_reviews > 500:
            competition_score -= 10
        elif avg_reviews < 80:
            competition_score += 8
    if len(valid_rating) > 0 and float(valid_rating.mean()) >= 4.6:
        competition_score -= 8
    competition_score = clamp(competition_score)

    volume_weight_g = product.length_cm * product.width_cm * product.height_cm / 6000 * 1000
    billable_weight = max(product.weight_g, volume_weight_g)
    logistics_score = clamp(95 - billable_weight / 18)

    risks = detect_risks(product)
    risk_score = clamp(95 - len(risks) * 18)

    content_seed = f"{product.name} {product.category} {product.supplier_notes} {product.competitor_notes}"
    content_score = 55
    if len(content_seed) > 120:
        content_score += 15
    if any(word in content_seed.lower() for word in ["gift", "portable", "home", "car", "pet", "kitchen", "beauty", "storage", "礼物", "便携", "收纳", "厨房"]):
        content_score += 12
    if product.selling_price >= 8:
        content_score += 5
    content_score = clamp(content_score)

    total_score = clamp(
        profit_score * 0.28
        + demand_score * 0.22
        + competition_score * 0.17
        + logistics_score * 0.15
        + risk_score * 0.10
        + content_score * 0.08
    )

    if total_score >= 78:
        decision = "优先小批量测试"
    elif total_score >= 65:
        decision = "可以测试，但要控制预算"
    elif total_score >= 50:
        decision = "谨慎观察，先补充数据"
    else:
        decision = "暂不建议上新"

    return ScoreResult(
        profit_score=profit_score,
        demand_score=demand_score,
        competition_score=competition_score,
        logistics_score=logistics_score,
        risk_score=risk_score,
        content_score=content_score,
        total_score=total_score,
        unit_profit=round(unit_profit, 2),
        margin_rate=round(margin_rate, 4),
        breakeven_roas=round(breakeven_roas, 2),
        decision=decision,
        risk_flags=risks,
    )


def extract_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    text = text.strip()

    # 直接 JSON
    try:
        return json.loads(text)
    except Exception:
        pass

    # ```json ... ```
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass

    # 找第一个大括号对象
    obj = re.search(r"(\{.*\})", text, re.S)
    if obj:
        try:
            return json.loads(obj.group(1))
        except Exception:
            pass

    return {"raw_text": text}


def estimate_tokens(*texts: str) -> int:
    chars = sum(len(t or "") for t in texts)
    return int(chars / 3.2) + 1


def llm_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int = 1800,
) -> Tuple[Dict[str, Any], Dict[str, int], Optional[str]]:
    if OpenAI is None:
        return {}, {"input_tokens_est": 0, "output_tokens_est": 0}, "openai 包未安装，请运行 pip install openai"
    if not api_key:
        return {}, {"input_tokens_est": 0, "output_tokens_est": 0}, "未设置 API Key，已跳过 AI 深度分析"

    try:
        client = OpenAI(api_key=api_key)
        input_payload = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs = {
            "model": model,
            "input": input_payload,
            "max_output_tokens": max_output_tokens,
        }
        try:
            response = client.responses.create(**kwargs)
        except TypeError:
            kwargs.pop("max_output_tokens", None)
            response = client.responses.create(**kwargs)

        output_text = getattr(response, "output_text", None)
        if not output_text:
            output_text = str(response)

        parsed = extract_json(output_text)
        usage = {"input_tokens_est": estimate_tokens(system_prompt, user_prompt), "output_tokens_est": estimate_tokens(output_text)}
        return parsed, usage, None
    except Exception as e:
        return {}, {"input_tokens_est": estimate_tokens(system_prompt, user_prompt), "output_tokens_est": 0}, str(e)


# =========================
# Agent Prompt
# =========================

SYSTEM_PROMPT = """
你是一个跨境电商 Temu / Amazon / TikTok Shop 选品与上新专家。
你的任务不是编故事，而是基于用户提供的数据做保守、可执行的商业判断。

规则：
1. 不要假装你看到了用户没提供的数据。
2. 数据不足时要明确写“需要补充数据”。
3. 重点关注利润、竞争、履约、合规、素材难度、复盘指标。
4. 输出必须是严格 JSON，不要 Markdown，不要解释 JSON 之外的内容。
5. 所有建议要适合“一件代发小批量测试 -> 出单后海外仓备货”的打法。
""".strip()


def product_context(product: ProductInput, score: ScoreResult, competitors: pd.DataFrame) -> str:
    comp_records = competitors.fillna("").head(30).to_dict(orient="records") if not competitors.empty else []
    payload = {
        "product": asdict(product),
        "rule_score": asdict(score),
        "competitors_sample": comp_records,
        "competitor_count": int(len(competitors)),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def prompt_market_analysis(context: str) -> str:
    return f"""
请作为【选品分析 Agent】分析以下产品是否值得做 Temu 一件代发测试。

输入数据：
{context}

请返回 JSON，格式如下：
{{
  "summary": "一句话结论",
  "target_customer": ["目标人群1", "目标人群2"],
  "buying_motives": ["购买动机1", "购买动机2"],
  "opportunity_points": ["机会点1", "机会点2"],
  "main_risks": ["风险1", "风险2"],
  "data_gaps": ["还需要补充的数据1"],
  "test_strategy": {{
    "first_batch_sku_count": 0,
    "daily_budget_suggestion": "",
    "test_days": 0,
    "stop_loss_rule": "",
    "scale_rule": ""
  }}
}}
""".strip()


def prompt_competitor_analysis(context: str) -> str:
    return f"""
请作为【竞品拆解 Agent】拆解竞品和评论痛点。

输入数据：
{context}

请返回 JSON，格式如下：
{{
  "price_positioning": "价格带判断",
  "competitor_patterns": ["竞品常见卖法1", "竞品常见卖法2"],
  "review_pain_points": ["评论痛点1", "评论痛点2"],
  "differentiation_angles": ["差异化角度1", "差异化角度2"],
  "avoid_angles": ["不建议主打的角度1"],
  "winning_offer": "建议主卖点组合"
}}
""".strip()


def prompt_listing_generator(context: str) -> str:
    return f"""
请作为【上新内容 Agent】生成 Temu / 跨境电商上新素材，语言以英文为主，中文解释为辅。

输入数据：
{context}

请返回 JSON，格式如下：
{{
  "english_title_options": ["标题1", "标题2", "标题3"],
  "five_bullets": ["bullet1", "bullet2", "bullet3", "bullet4", "bullet5"],
  "short_description": "英文短描述",
  "search_keywords": ["keyword1", "keyword2"],
  "main_image_ideas": ["主图方案1", "主图方案2"],
  "detail_page_sections": [
    {{"section": "模块名", "copy": "文案", "visual": "画面建议"}}
  ],
  "image_prompts": ["AI 图片提示词1", "AI 图片提示词2"],
  "tiktok_short_video_scripts": [
    {{"hook": "开头钩子", "shots": ["镜头1", "镜头2"], "cta": "结尾行动"}}
  ]
}}
""".strip()


def prompt_review_agent(context: str) -> str:
    return f"""
请作为【复盘决策 Agent】制定测试后的数据判断规则。

输入数据：
{context}

请返回 JSON，格式如下：
{{
  "dashboard_metrics": ["需要每天记录的指标1", "指标2"],
  "day_3_judgement": {{"continue": "继续条件", "adjust": "调整条件", "stop": "停止条件"}},
  "day_7_judgement": {{"continue": "继续条件", "scale": "放大条件", "stop": "停止条件"}},
  "optimization_actions": ["优化动作1", "优化动作2"],
  "overseas_warehouse_rule": "什么情况下考虑海外仓备货",
  "next_agent_tasks": ["下一步让 Agent 做的任务1", "任务2"]
}}
""".strip()


def run_ai_agents(
    api_key: str,
    model: str,
    product: ProductInput,
    score: ScoreResult,
    competitors: pd.DataFrame,
    mode: str,
) -> Dict[str, Any]:
    context = product_context(product, score, competitors)
    result: Dict[str, Any] = {
        "mode": mode,
        "model": model,
        "errors": [],
        "token_plan": {
            "strategy": "先规则评分，再只对高潜力产品做 AI 深度分析；低预算模式合并任务，标准/深度模式拆 Agent。",
            "estimated_input_tokens": 0,
            "estimated_output_tokens": 0,
        },
    }

    tasks = []
    if mode == "低成本：只做总分析":
        merged_prompt = f"""
请一次性完成：选品分析、竞品拆解、上新素材、复盘规则。

输入数据：
{context}

请返回 JSON，格式如下：
{{
  "market_analysis": {{"summary": "", "opportunity_points": [], "main_risks": [], "test_strategy": {{}}}},
  "competitor_analysis": {{"price_positioning": "", "review_pain_points": [], "differentiation_angles": []}},
  "listing_generator": {{"english_title_options": [], "five_bullets": [], "image_prompts": [], "tiktok_short_video_scripts": []}},
  "review_agent": {{"dashboard_metrics": [], "day_3_judgement": {{}}, "day_7_judgement": {{}}, "overseas_warehouse_rule": ""}}
}}
""".strip()
        tasks.append(("merged", merged_prompt, 2600))
    else:
        tasks.extend([
            ("market_analysis", prompt_market_analysis(context), 1800),
            ("competitor_analysis", prompt_competitor_analysis(context), 1600),
            ("listing_generator", prompt_listing_generator(context), 2600),
            ("review_agent", prompt_review_agent(context), 1600),
        ])
        if mode == "深度：多 Agent 全量分析":
            deep_prompt = f"""
请作为【老板视角最终审查 Agent】审查前面规则评分是否过于乐观，并给出最终执行清单。

输入数据：
{context}

请返回 JSON：
{{
  "final_decision": "最终结论",
  "why_now": ["为什么现在值得/不值得做"],
  "must_verify_before_listing": ["上架前必须确认事项"],
  "first_72h_execution_checklist": ["动作1", "动作2"],
  "boss_note": "给老板看的简短备注"
}}
""".strip()
            tasks.append(("final_review", deep_prompt, 1600))

    progress = st.progress(0)
    for i, (name, prompt, max_tokens) in enumerate(tasks, start=1):
        with st.spinner(f"正在运行 {name}..."):
            parsed, usage, err = llm_json(api_key, model, SYSTEM_PROMPT, prompt, max_tokens)
        result["token_plan"]["estimated_input_tokens"] += usage.get("input_tokens_est", 0)
        result["token_plan"]["estimated_output_tokens"] += usage.get("output_tokens_est", 0)
        if err:
            result["errors"].append({"agent": name, "error": err})
        result[name] = parsed
        progress.progress(int(i / len(tasks) * 100))

    return result


# =========================
# 报告生成
# =========================

def fallback_analysis(product: ProductInput, score: ScoreResult, competitors: pd.DataFrame) -> Dict[str, Any]:
    strengths = []
    risks = list(score.risk_flags)

    if score.margin_rate >= 0.25:
        strengths.append("毛利空间相对健康，具备小额广告测试空间")
    else:
        risks.append("毛利偏薄，建议压低采购/物流成本或提高售价")

    if score.logistics_score >= 75:
        strengths.append("重量/体积适合跨境小包或一件代发测试")
    else:
        risks.append("物流维度一般，建议重点核算体积重和退货损耗")

    if score.competition_score >= 65:
        strengths.append("竞品压力暂时可控，有机会通过差异化素材切入")
    else:
        risks.append("竞品压力较大，需要更强价格优势或差异化卖点")

    if competitors.empty:
        risks.append("缺少竞品数据，当前判断可信度有限")

    return {
        "market_analysis": {
            "summary": f"规则评分 {score.total_score}/100，结论：{score.decision}",
            "opportunity_points": strengths or ["可先补充竞品销量、价格带、评论痛点后再判断"],
            "main_risks": risks or ["暂无明显风险，但仍需核实平台合规与物流限制"],
            "data_gaps": ["竞品真实销量", "近 30 天价格变化", "差评痛点", "供应商稳定性", "物流报价"],
            "test_strategy": {
                "first_batch_sku_count": 1,
                "daily_budget_suggestion": "先用低预算验证点击率和转化，不要一开始大规模备货",
                "test_days": 7,
                "stop_loss_rule": "连续 3 天无点击或有点击无加购，先停投改图/标题",
                "scale_rule": "7 天内有稳定出单且毛利为正，再增加 SKU 或考虑小批量备货",
            },
        },
        "competitor_analysis": {
            "price_positioning": "根据当前输入数据做初步价格带判断，建议继续补充竞品价格与销量",
            "review_pain_points": ["从差评中提炼质量、尺寸、材质、安装、物流破损等痛点"],
            "differentiation_angles": ["更清晰的场景图", "更低使用门槛", "套装组合", "礼品属性", "收纳/便携卖点"],
        },
        "listing_generator": {
            "english_title_options": [
                f"{product.name} for Home, Portable and Easy to Use",
                f"Practical {product.name}, Lightweight Everyday Essential",
                f"Multi-Use {product.name} for Daily Convenience",
            ],
            "five_bullets": [
                "Designed for everyday use with a simple and practical structure.",
                "Lightweight and easy to carry, suitable for home, travel, or office scenes.",
                "A useful gift choice for friends, family, and daily lifestyle needs.",
                "Clear usage scenarios help customers understand the value at first glance.",
                "Recommended for small-batch testing before scaling inventory.",
            ],
            "image_prompts": [
                f"High-converting ecommerce product photo of {product.name}, clean background, lifestyle scene, bright natural light, premium details, no text, no watermark",
                f"Temu style main image for {product.name}, product centered, usage scenario visible, clean composition, realistic lighting, high resolution",
            ],
        },
        "review_agent": {
            "dashboard_metrics": ["曝光", "点击率", "加购率", "转化率", "订单数", "退款率", "单件毛利"],
            "day_3_judgement": {
                "continue": "有点击、有加购或至少 1 单，继续测试",
                "adjust": "有曝光无点击，优先换主图和标题",
                "stop": "曝光低且点击低，暂停并重新选品",
            },
            "day_7_judgement": {
                "scale": "7 天内稳定出单且毛利为正，可增加预算或扩展 SKU",
                "continue": "有零星订单但数据不足，继续低预算观察",
                "stop": "无订单且无加购，停止该品测试",
            },
            "overseas_warehouse_rule": "连续 2-3 周稳定出单、退货率可控、毛利为正后，再考虑海外仓小批量备货",
        },
    }


def build_markdown_report(report: Dict[str, Any]) -> str:
    product = report["product"]
    score = report["score"]
    ai = report.get("ai", {})
    fallback = report.get("fallback", {})

    def pick(path: List[str], default: Any = None) -> Any:
        cur: Any = ai if ai else fallback
        for p in path:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                return default
        return cur

    market = pick(["market_analysis"], fallback.get("market_analysis", {})) or {}
    comp = pick(["competitor_analysis"], fallback.get("competitor_analysis", {})) or {}
    listing = pick(["listing_generator"], fallback.get("listing_generator", {})) or {}
    review = pick(["review_agent"], fallback.get("review_agent", {})) or {}

    lines = []
    lines.append(f"# {product['name']} 选品测试报告")
    lines.append("")
    lines.append(f"生成时间：{report['created_at']}")
    lines.append(f"目标市场：{product['target_market']}")
    lines.append(f"类目：{product['category']}")
    lines.append("")
    lines.append("## 1. 评分结论")
    lines.append(f"- 总分：{score['total_score']}/100")
    lines.append(f"- 决策：{score['decision']}")
    lines.append(f"- 单件预估利润：{score['unit_profit']}")
    lines.append(f"- 预估利润率：{round(score['margin_rate'] * 100, 2)}%")
    lines.append(f"- 盈亏平衡 ROAS：{score['breakeven_roas']}")
    lines.append("")
    lines.append("## 2. 机会点")
    for item in market.get("opportunity_points", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 3. 主要风险")
    for item in market.get("main_risks", score.get("risk_flags", [])):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 4. 竞品洞察")
    lines.append(f"价格定位：{comp.get('price_positioning', '')}")
    for item in comp.get("differentiation_angles", []):
        lines.append(f"- 差异化：{item}")
    lines.append("")
    lines.append("## 5. 上新素材")
    for title in listing.get("english_title_options", []):
        lines.append(f"- 标题：{title}")
    for bullet in listing.get("five_bullets", []):
        lines.append(f"- Bullet：{bullet}")
    lines.append("")
    lines.append("## 6. 复盘规则")
    for metric in review.get("dashboard_metrics", []):
        lines.append(f"- {metric}")
    if review.get("overseas_warehouse_rule"):
        lines.append(f"海外仓规则：{review.get('overseas_warehouse_rule')}")
    return "\n".join(lines)


# =========================
# UI
# =========================

def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container { padding-top: 2rem; max-width: 1180px; }
        .hero {
            padding: 24px 26px;
            border-radius: 26px;
            background: linear-gradient(135deg, #fff7ed 0%, #eef2ff 45%, #ecfeff 100%);
            border: 1px solid rgba(255, 134, 72, 0.25);
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
            margin-bottom: 18px;
        }
        .hero h1 { margin: 0; font-size: 34px; letter-spacing: -0.03em; }
        .hero p { margin: 8px 0 0 0; color: #475569; font-size: 16px; }
        .pill {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(15, 23, 42, 0.08);
            margin-right: 8px;
            font-size: 13px;
            color: #334155;
        }
        .card {
            padding: 18px;
            border-radius: 22px;
            background: white;
            border: 1px solid rgba(15, 23, 42, 0.08);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
            margin-bottom: 12px;
        }
        .small-muted { color: #64748b; font-size: 13px; }
        .score-big { font-size: 44px; font-weight: 800; letter-spacing: -0.05em; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    if "reports" not in st.session_state:
        st.session_state.reports = []


def render_hero() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <span class="pill">AI 选品</span>
            <span class="pill">竞品拆解</span>
            <span class="pill">上新素材</span>
            <span class="pill">复盘决策</span>
            <h1>{APP_NAME}</h1>
            <p>从“一件代发测试”到“海外仓备货”的跨境电商小闭环。先低成本验证，再决定是否放大。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_config() -> Dict[str, Any]:
    st.sidebar.title("⚙️ Agent 设置")
    api_key = st.sidebar.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="也可以通过环境变量 OPENAI_API_KEY 设置",
    )
    model = st.sidebar.text_input("模型名称", value=DEFAULT_MODEL)
    mode = st.sidebar.radio(
        "Token Plan",
        options=["低成本：只做总分析", "标准：拆分 4 个 Agent", "深度：多 Agent 全量分析"],
        index=1,
    )
    st.sidebar.divider()
    st.sidebar.caption("建议：先用低成本模式批量筛，再只对高分产品用深度模式。")
    return {"api_key": api_key, "model": model, "mode": mode}


def render_product_form() -> Tuple[ProductInput, pd.DataFrame, bool]:
    st.subheader("🧪 新建选品测试")

    with st.form("product_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("产品名称", value="Portable Mini Sealing Machine")
            category = st.text_input("类目", value="Kitchen / Home Gadget")
            target_market = st.text_input("目标市场", value="US / EU")
            selling_price = st.number_input("计划售价", min_value=0.0, value=12.99, step=0.1)
            supplier_cost = st.number_input("1688/供应商成本", min_value=0.0, value=2.3, step=0.1)
            domestic_shipping = st.number_input("国内段/打包成本", min_value=0.0, value=0.4, step=0.1)
            international_shipping = st.number_input("国际物流预估", min_value=0.0, value=2.8, step=0.1)
        with col2:
            platform_fee_rate = st.slider("平台佣金/服务费比例", 0.0, 0.5, 0.12, 0.01)
            ad_cost_rate = st.slider("测试期广告成本比例", 0.0, 0.8, 0.18, 0.01)
            return_loss_rate = st.slider("退货/售后损耗比例", 0.0, 0.5, 0.06, 0.01)
            weight_g = st.number_input("实重 g", min_value=0.0, value=120.0, step=10.0)
            length_cm = st.number_input("长 cm", min_value=0.0, value=12.0, step=1.0)
            width_cm = st.number_input("宽 cm", min_value=0.0, value=5.0, step=1.0)
            height_cm = st.number_input("高 cm", min_value=0.0, value=3.0, step=1.0)

        supplier_notes = st.text_area(
            "供应商/产品信息",
            value="1688 有多家供应商，支持贴牌；产品主打便携、厨房食品袋密封；有 USB 充电款和普通电池款。",
            height=100,
        )
        competitor_notes = st.text_area(
            "竞品信息/评论痛点粘贴区",
            value=(
                "Amazon competitor price $13.99 rating 4.3 reviews 860 pain point: weak sealing, battery drains fast\n"
                "Temu similar product price $8.99 sales 1200 pain point: looks cheap, package damaged\n"
                "TikTok viral video: kitchen organization gadget, impulse buy, good for snacks"
            ),
            height=130,
        )

        uploaded_file = st.file_uploader(
            "可选：上传竞品 CSV",
            type=["csv"],
            help="建议列：source,title,price,rating,reviews,sales,pain_points,url",
        )

        st.markdown("#### 已有测试数据，可为空")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            impressions = st.number_input("曝光", min_value=0.0, value=0.0, step=100.0)
        with m2:
            clicks = st.number_input("点击", min_value=0.0, value=0.0, step=10.0)
        with m3:
            carts = st.number_input("加购", min_value=0.0, value=0.0, step=1.0)
        with m4:
            orders = st.number_input("订单", min_value=0.0, value=0.0, step=1.0)

        run_button = st.form_submit_button("🚀 运行选品 Agent", use_container_width=True)

    product = ProductInput(
        name=name,
        category=category,
        target_market=target_market,
        selling_price=safe_float(selling_price),
        supplier_cost=safe_float(supplier_cost),
        domestic_shipping=safe_float(domestic_shipping),
        international_shipping=safe_float(international_shipping),
        platform_fee_rate=safe_float(platform_fee_rate),
        ad_cost_rate=safe_float(ad_cost_rate),
        return_loss_rate=safe_float(return_loss_rate),
        weight_g=safe_float(weight_g),
        length_cm=safe_float(length_cm),
        width_cm=safe_float(width_cm),
        height_cm=safe_float(height_cm),
        supplier_notes=supplier_notes,
        competitor_notes=competitor_notes,
        existing_metrics={"impressions": impressions, "clicks": clicks, "carts": carts, "orders": orders},
    )
    competitors = normalize_competitor_df(uploaded_file, competitor_notes)
    return product, competitors, run_button


def metric_card(label: str, value: str, help_text: str = "") -> None:
    st.metric(label, value, help=help_text if help_text else None)


def render_score(score: ScoreResult) -> None:
    st.markdown("### 📊 规则评分")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("总分", f"{score.total_score}/100")
    with c2:
        metric_card("决策", score.decision)
    with c3:
        metric_card("单件利润", f"{score.unit_profit:.2f}")
    with c4:
        metric_card("利润率", f"{score.margin_rate * 100:.1f}%")

    score_rows = pd.DataFrame([
        {"维度": "利润空间", "分数": score.profit_score},
        {"维度": "需求热度", "分数": score.demand_score},
        {"维度": "竞争强度", "分数": score.competition_score},
        {"维度": "物流友好", "分数": score.logistics_score},
        {"维度": "风险控制", "分数": score.risk_score},
        {"维度": "素材潜力", "分数": score.content_score},
    ])
    st.dataframe(score_rows, use_container_width=True, hide_index=True)

    if score.risk_flags:
        st.warning("\n".join([f"- {x}" for x in score.risk_flags]))


def render_json_section(title: str, data: Any) -> None:
    st.markdown(f"### {title}")
    if not data:
        st.info("暂无 AI 输出，当前显示规则分析结果。")
        return
    if isinstance(data, dict):
        st.json(data, expanded=False)
    else:
        st.write(data)


def render_report(report: Dict[str, Any]) -> None:
    score = ScoreResult(**report["score"])
    competitors = pd.DataFrame(report.get("competitors", []))
    ai = report.get("ai", {})
    fallback = report.get("fallback", {})

    render_score(score)

    if not competitors.empty:
        st.markdown("### 🕵️ 竞品数据")
        st.dataframe(competitors, use_container_width=True, hide_index=True)

    if ai.get("errors"):
        with st.expander("AI 调用错误/提示"):
            st.json(ai.get("errors"), expanded=False)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["选品判断", "竞品洞察", "上新素材", "复盘规则", "下载报告"])

    source = ai if ai and not (len(ai.keys()) <= 4 and ai.get("errors")) else fallback
    if "merged" in source and isinstance(source["merged"], dict):
        source = source["merged"]

    with tab1:
        render_json_section("🎯 选品判断", source.get("market_analysis", fallback.get("market_analysis")))
        if source.get("final_review"):
            render_json_section("老板视角最终审查", source.get("final_review"))
    with tab2:
        render_json_section("⚔️ 竞品洞察", source.get("competitor_analysis", fallback.get("competitor_analysis")))
    with tab3:
        render_json_section("✨ 上新素材", source.get("listing_generator", fallback.get("listing_generator")))
    with tab4:
        render_json_section("🔁 复盘规则", source.get("review_agent", fallback.get("review_agent")))
        if ai.get("token_plan"):
            st.markdown("#### Token Plan")
            st.json(ai.get("token_plan"), expanded=False)
    with tab5:
        report_json = json.dumps(report, ensure_ascii=False, indent=2)
        md = build_markdown_report(report)
        st.download_button(
            "下载 JSON 报告",
            data=report_json,
            file_name=f"temu_agent_report_{report['id']}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "下载 Markdown 报告",
            data=md,
            file_name=f"temu_agent_report_{report['id']}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.text_area("Markdown 预览", value=md, height=420)


def render_history() -> None:
    st.subheader("📚 历史报告")
    if not st.session_state.reports:
        st.info("还没有报告。运行一次 Agent 后会显示在这里。")
        return

    options = [f"{r['created_at']} | {r['product']['name']} | {r['score']['total_score']}/100" for r in st.session_state.reports]
    idx = st.selectbox("选择报告", range(len(options)), format_func=lambda i: options[i])
    render_report(st.session_state.reports[idx])


def render_template_tab() -> None:
    st.subheader("📄 竞品 CSV 模板")
    template = pd.DataFrame([
        {
            "source": "Amazon",
            "title": "Portable Mini Bag Sealer",
            "price": 13.99,
            "rating": 4.3,
            "reviews": 860,
            "sales": 0,
            "pain_points": "weak sealing, battery drains fast",
            "url": "https://example.com/product",
        },
        {
            "source": "Temu",
            "title": "Mini Heat Sealer for Snack Bags",
            "price": 8.99,
            "rating": 4.5,
            "reviews": 240,
            "sales": 1200,
            "pain_points": "cheap plastic feeling, package damaged",
            "url": "",
        },
    ])
    st.dataframe(template, use_container_width=True, hide_index=True)
    st.download_button(
        "下载 CSV 模板",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name="competitor_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("### 可替换的数据源接口")
    st.code(
        """
# 你后续可以把自己的合规数据源接到这里：
def fetch_competitors_from_your_api(keyword: str) -> pd.DataFrame:
    # 1. 调用你有权限使用的第三方 API 或自有数据库
    # 2. 返回字段：source,title,price,rating,reviews,sales,pain_points,url
    # 3. 不建议直接写平台爬虫，优先用授权 API、人工导出、数据服务商或自有数据
    return pd.DataFrame(columns=["source", "title", "price", "rating", "reviews", "sales", "pain_points", "url"])
        """.strip(),
        language="python",
    )


def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon="🛒", layout="wide")
    inject_css()
    init_state()
    config = sidebar_config()
    render_hero()

    main_tab, history_tab, template_tab = st.tabs(["运行 Agent", "历史报告", "CSV 模板/数据源"])

    with main_tab:
        product, competitors, run_button = render_product_form()
        if run_button:
            score = score_product(product, competitors)
            fallback = fallback_analysis(product, score, competitors)

            ai_result: Dict[str, Any] = {}
            if config["api_key"]:
                ai_result = run_ai_agents(
                    api_key=config["api_key"],
                    model=config["model"],
                    product=product,
                    score=score,
                    competitors=competitors,
                    mode=config["mode"],
                )
            else:
                ai_result = {
                    "mode": "no_api_key",
                    "model": config["model"],
                    "errors": [{"agent": "all", "error": "未设置 API Key，只运行规则评分和本地 fallback 分析"}],
                    "token_plan": {"estimated_input_tokens": 0, "estimated_output_tokens": 0},
                }

            report = {
                "id": make_report_id(product.name),
                "created_at": now_text(),
                "product": asdict(product),
                "score": asdict(score),
                "competitors": competitors.fillna("").to_dict(orient="records"),
                "fallback": fallback,
                "ai": ai_result,
            }
            st.session_state.reports.insert(0, report)
            st.success("Agent 已完成分析。")
            render_report(report)

    with history_tab:
        render_history()

    with template_tab:
        render_template_tab()


if __name__ == "__main__":
    main()
