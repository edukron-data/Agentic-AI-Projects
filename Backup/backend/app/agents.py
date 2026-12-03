import os
import re
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from dotenv import load_dotenv

from .database import connect

load_dotenv()

AGENT_LABELS = {
    "intent_agent": "Intent router",
    "order_agent": "Order specialist",
    "product_agent": "Product specialist",
    "returns_agent": "Returns specialist",
    "loyalty_agent": "Loyalty specialist",
    "policy_agent": "Store policy specialist",
    "response_agent": "Response writer",
}


class SupportState(TypedDict):
    customer_id: int
    question: str
    intent: str
    context: str
    answer: str
    llm_mode: str


def _intent_agent(state: SupportState) -> dict[str, str]:
    question = state["question"].lower()
    if any(word in question for word in ("return", "refund", "exchange", "damaged")):
        intent = "returns"
    elif any(word in question for word in ("order", "delivery", "tracking", "shipped")):
        intent = "order"
    elif any(word in question for word in ("product", "price", "stock", "available", "recommend")):
        intent = "product"
    elif any(word in question for word in ("points", "loyalty", "rewards", "membership")):
        intent = "loyalty"
    else:
        intent = "policy"
    return {"intent": intent}


def _order_agent(state: SupportState) -> dict[str, str]:
    requested_id = re.search(r"\b(?:order\s*#?\s*)(\d+)\b", state["question"], re.I)
    with connect() as connection:
        if requested_id:
            order = connection.execute(
                "SELECT id, status, order_date, total FROM orders WHERE id = ? AND customer_id = ?",
                (int(requested_id.group(1)), state["customer_id"]),
            ).fetchone()
        else:
            order = connection.execute(
                """
                SELECT id, status, order_date, total FROM orders
                WHERE customer_id = ? ORDER BY order_date DESC, id DESC LIMIT 1
                """,
                (state["customer_id"],),
            ).fetchone()
    if order is None:
        context = "No matching order was found for this signed-in customer. Ask them to verify the order number."
    else:
        context = (
            f"Order #{order['id']}: status {order['status']}, placed {order['order_date']}, "
            f"total ${order['total']:.2f}."
        )
    return {"context": context}


def _product_agent(state: SupportState) -> dict[str, str]:
    terms = [term for term in re.findall(r"[a-zA-Z]{4,}", state["question"].lower())
             if term not in {"product", "price", "stock", "available", "recommend"}]
    with connect() as connection:
        products = connection.execute(
            "SELECT name, category, price, stock FROM products ORDER BY id LIMIT 1000"
        ).fetchall()
    matches = [
        product for product in products
        if not terms or any(term in product["name"].lower() or term in product["category"].lower()
                            for term in terms)
    ][:5]
    if not matches:
        context = "No direct product match was found. Ask what category, style, or budget the customer prefers."
    else:
        context = "Catalog matches: " + "; ".join(
            f"{item['name']} ({item['category']}) ${item['price']:.2f}, "
            f"{item['stock']} in stock"
            for item in matches
        )
    return {"context": context}


def _returns_agent(state: SupportState) -> dict[str, str]:
    with connect() as connection:
        policies = connection.execute(
            "SELECT topic, details FROM support_policies WHERE topic IN ('returns', 'refunds')"
        ).fetchall()
    return {"context": " ".join(f"{row['topic'].title()}: {row['details']}" for row in policies)}


def _loyalty_agent(state: SupportState) -> dict[str, str]:
    return {
        "context": (
            "This demo store does not calculate loyalty balances yet. Do not invent a points "
            "balance; explain that rewards information is not available in this demo."
        )
    }


def _policy_agent(state: SupportState) -> dict[str, str]:
    with connect() as connection:
        policies = connection.execute(
            "SELECT topic, details FROM support_policies ORDER BY id"
        ).fetchall()
    return {"context": " ".join(f"{row['topic'].title()}: {row['details']}" for row in policies)}


def _response_agent(state: SupportState) -> dict[str, str]:
    token = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not token:
        answer = (
            f"{state['context']} "
            "This response uses the local demo knowledge base. Set OPENAI_API_KEY to enable "
            "OpenAI model-generated answers."
        )
        return {"answer": answer, "llm_mode": "local-demo"}

    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful retail support assistant. Answer clearly and briefly "
                        "using only the supplied store context. Never invent order, policy, or "
                        "loyalty details. If the context lacks an answer, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Customer question: {state['question']}\nStore context: {state['context']}",
                },
            ],
            "temperature": 0.2,
            "max_tokens": 250,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    payload = response.json()
    answer = payload["choices"][0]["message"]["content"]
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("OpenAI returned an empty chat response.")
    return {"answer": answer.strip(), "llm_mode": f"openai:{model}"}


workflow = StateGraph(SupportState)
workflow.add_node("intent_agent", _intent_agent)
workflow.add_node("order_agent", _order_agent)
workflow.add_node("product_agent", _product_agent)
workflow.add_node("returns_agent", _returns_agent)
workflow.add_node("loyalty_agent", _loyalty_agent)
workflow.add_node("policy_agent", _policy_agent)
workflow.add_node("response_agent", _response_agent)

workflow.add_edge(START, "intent_agent")
workflow.add_conditional_edges(
    "intent_agent",
    lambda state: state["intent"],
    {
        "order": "order_agent",
        "product": "product_agent",
        "returns": "returns_agent",
        "loyalty": "loyalty_agent",
        "policy": "policy_agent",
    },
)
for agent_name in (
    "order_agent",
    "product_agent",
    "returns_agent",
    "loyalty_agent",
    "policy_agent",
):
    workflow.add_edge(agent_name, "response_agent")
workflow.add_edge("response_agent", END)

support_graph = workflow.compile()


def answer_question(customer_id: int, question: str) -> dict[str, str]:
    result = support_graph.invoke(
        {
            "customer_id": customer_id,
            "question": question,
            "intent": "",
            "context": "",
            "answer": "",
            "llm_mode": "",
        }
    )
    return {
        "answer": result["answer"],
        "intent": result["intent"],
        "llm_mode": result["llm_mode"],
    }


def stream_question(customer_id: int, question: str):
    state: SupportState = {
        "customer_id": customer_id,
        "question": question,
        "intent": "",
        "context": "",
        "answer": "",
        "llm_mode": "",
    }
    for update in support_graph.stream(state, stream_mode="updates"):
        for node_name, values in update.items():
            state.update(values)
            yield {
                "type": "progress",
                "agent": node_name,
                "label": AGENT_LABELS[node_name],
                "status": "completed",
                "intent": state["intent"],
                "completed": list(
                    name for name in AGENT_LABELS if name in _completed_nodes(update, node_name)
                ),
            }
    yield {
        "type": "answer",
        "answer": state["answer"],
        "intent": state["intent"],
        "llm_mode": state["llm_mode"],
    }


def _completed_nodes(update: dict, current_node: str) -> set[str]:
    # The graph is linear after routing; node updates are emitted one at a time.
    # Streaming clients track progress from the individual events.
    return {current_node}
