import glob
import json
import os
import re
from typing import Literal
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
import mock_llm
from llm_client import call_llm, run_client_demos

os.makedirs("outputs", exist_ok=True)
VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


def prompt_value_to_messages(prompt_val) -> list[dict[str, str]]:
    """Convert a LangChain PromptValue into role/content message dicts for call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    out = []
    for m in prompt_val.to_messages():
        r = role_map.get(getattr(m, "type", "human"), "user")
        out.append({"role": r, "content": m.content})
    return out


def lc_call_llm(prompt_val) -> str:
    """Plain function plugged into LangChain pipe operator."""
    return call_llm(prompt_value_to_messages(prompt_val), temperature=0.0, max_tokens=300)


# --- TASK 1: Client Demos ---
print("=== TASK 1: CLIENT DEMOS ===")
demos = run_client_demos()
for k, v in demos.items():
    print(f"  {k}: {v}")

# --- TASK 2: Ticket Classification ---
tickets_all = pd.read_csv("data/raw/tickets.csv")
readable = tickets_all[tickets_all["text"].fillna("").str.strip() != "..."].copy().reset_index(drop=True)
few_shot_df = pd.read_csv("data/raw/few_shot_examples.csv")
few_shot_block = "\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in few_shot_df.iterrows()
)

weak_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET CLASSIFIER. Classify the ticket."),
    ("human", "{ticket_text}"),
])
zero_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET CLASSIFIER. You are a Tata Play support triage specialist. "
        "Classify the customer ticket into one of these exact categories: "
        "billing, signal, plan_change, cancellation. "
        "Do not invent or create new labels. Respond with only the label.",
    ),
    ("human", "{ticket_text}"),
])
few_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET CLASSIFIER. You are a Tata Play support triage specialist. "
        "Classify the customer ticket into one of these exact categories: "
        "billing, signal, plan_change, cancellation. "
        "Do not invent or create new labels. Respond with only the label.\n\n"
        f"{few_shot_block}",
    ),
    ("human", "{ticket_text}"),
])

weak_chain = weak_prompt | lc_call_llm | StrOutputParser()
zero_chain = zero_prompt | lc_call_llm | StrOutputParser()
few_chain = few_prompt | lc_call_llm | StrOutputParser()


def run_classifier_bench(chain, df_t):
    mock_llm.reset()
    before_calls = mock_llm._state["calls"]
    preds = [chain.invoke({"ticket_text": t}).strip() for t in df_t["text"]]
    after_calls = mock_llm._state["calls"]
    # 146 base calls + 3 retries per 429 -> est recovered = (after_calls - before_calls - len(df_t)) // 3
    recovered = max(0, (after_calls - before_calls - len(df_t)) // 3)
    valid_cnt = sum(p in VALID_LABELS for p in preds)
    correct_cnt = sum(p == y for p, y in zip(preds, df_t["true_category"]))
    acc = correct_cnt / len(df_t) * 100.0
    return preds, valid_cnt, correct_cnt, acc, recovered


weak_preds, w_val, w_cor, w_acc, w_rec = run_classifier_bench(weak_chain, readable)
zero_preds, z_val, z_cor, z_acc, z_rec = run_classifier_bench(zero_chain, readable)
few_preds, f_val, f_cor, f_acc, f_rec = run_classifier_bench(few_chain, readable)

print("\n=== TASK 2: CLASSIFICATION BENCHMARK (146 READABLE TICKETS) ===")
print(f"  Weak     : valid={w_val}/146, correct={w_cor}/146 ({w_acc:.2f}%), recovered_429={w_rec}")
print(f"  Zero-shot: valid={z_val}/146, correct={z_cor}/146 ({z_acc:.2f}%), recovered_429={z_rec}")
print(f"  Few-shot : valid={f_val}/146, correct={f_cor}/146 ({f_acc:.2f}%), recovered_429={f_rec}")

class_out = pd.DataFrame({
    "ticket_id": readable["ticket_id"],
    "true_category": readable["true_category"],
    "zero_shot": zero_preds,
    "few_shot": few_preds,
})
class_out.to_csv("outputs/ticket_classification.csv", index=False)

errors_few = class_out[class_out["few_shot"] != class_out["true_category"]]
print(f"  Few-shot errors ({len(errors_few)}):")
for _, er in errors_few.iterrows():
    txt_row = readable[readable["ticket_id"] == er["ticket_id"]].iloc[0]["text"]
    print(f"    {er['ticket_id']}: true={er['true_category']}, pred={er['few_shot']} | {txt_row}")

# --- TASK 3: Pydantic Structured Extraction with Retry ---
class TicketRecord(BaseModel):
    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

print("\n=== TASK 3: PYDANTIC HAND-MADE CHECKS ===")
try:
    m_ok = TicketRecord(subscriber_id="TP00100", category="billing", urgency="3", wants_refund=False)
    print(f"  Coerced string '3' -> urgency={m_ok.urgency} ({type(m_ok.urgency).__name__})")
except ValidationError as e:
    print("  Unexpected error:", e.errors())

for bad_kwargs in [{"subscriber_id": "TP00100", "category": "billing", "urgency": 9, "wants_refund": False},
                   {"subscriber_id": "TP00100", "category": "refund", "urgency": 3, "wants_refund": True}]:
    try:
        TicketRecord(**bad_kwargs)
    except ValidationError as e:
        first_err = e.errors()[0]
        print(f"  ValidationError for {bad_kwargs}: loc={first_err['loc']}, type={first_err['type']}")

parser = PydanticOutputParser(pydantic_object=TicketRecord)
extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract structured ticket fields.\n{format_instructions}"),
    ("human", "{ticket_text}"),
]).partial(format_instructions=parser.get_format_instructions())

mock_llm.reset()
before_ex = mock_llm._state["calls"]
jsonl_lines = []
outcomes = {"first_try": 0, "after_retry": 0, "manual_review": 0}
first_fail_non_json = 0
first_fail_schema = 0
refund_true_cnt = 0
null_sid_cnt = 0

for _, trow in tickets_all.iterrows():
    tid = trow["ticket_id"]
    raw_txt = "" if pd.isna(trow["text"]) else str(trow["text"])
    base_msgs = prompt_value_to_messages(extract_prompt.invoke({"ticket_text": raw_txt}))
    convo = list(base_msgs)

    parsed_obj = None
    attempts_used = 0
    status = "manual_review"
    first_err_kind = None

    for attempt_idx in range(3):  # initial + up to 2 retries
        attempts_used = attempt_idx + 1
        reply = call_llm(convo, temperature=0.0, max_tokens=300)
        try:
            parsed_obj = parser.parse(reply)
            status = "first_try" if attempt_idx == 0 else "after_retry"
            break
        except OutputParserException as exc:
            if attempt_idx == 0:
                if "Failed to parse" in str(exc) or "Invalid json" in str(exc).lower():
                    first_fail_non_json += 1
                    first_err_kind = "json"
                else:
                    first_fail_schema += 1
                    first_err_kind = "schema"
            convo.append({"role": "assistant", "content": reply})
            convo.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    outcomes[status] += 1
    if parsed_obj is not None:
        if parsed_obj.wants_refund:
            refund_true_cnt += 1
        if parsed_obj.subscriber_id is None:
            null_sid_cnt += 1
        rec_json_str = parsed_obj.model_dump_json()
        jsonl_lines.append(json.dumps({"ticket_id": tid, "status": status, "attempts": attempts_used, "record": json.loads(rec_json_str)}))
    else:
        jsonl_lines.append(json.dumps({"ticket_id": tid, "status": "manual_review", "attempts": attempts_used, "record": None}))

with open("outputs/ticket_extractions.jsonl", "w") as f:
    f.write("\n".join(jsonl_lines) + "\n")

after_ex = mock_llm._state["calls"]
rec_429_ex = max(0, (after_ex - before_ex - (outcomes["first_try"] + outcomes["after_retry"] * 2 + outcomes["manual_review"] * 3)) // 3)
print("\n=== TASK 3: EXTRACTION SUMMARY (150 TICKETS) ===")
print(f"  Outcomes: {outcomes} | First-attempt fails: non_json={first_fail_non_json}, schema={first_fail_schema}")
print(f"  Recovered 429s: ~{rec_429_ex} | Valid records: wants_refund=True -> {refund_true_cnt}, subscriber_id=None -> {null_sid_cnt}")

# --- TASK 4: ChromaDB RAG & Evaluation ---
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policy_docs() -> list[tuple[str, str]]:
    docs = []
    for path in sorted(glob.glob("data/policies/*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read()))
    return docs


ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client = chromadb.Client()


def build_rag_retriever(chunk_size: int, chunk_overlap: int, col_name: str):
    try:
        client.delete_collection(col_name)
    except Exception:
        pass
    col = client.create_collection(name=col_name, metadata={"hnsw:space": "cosine"}, embedding_function=ef)
    docs = load_policy_docs()
    ids, texts, metas = [], [], []
    per_file = {}
    for fname, content in docs:
        ch_list = chunk_text(content, size=chunk_size, overlap=chunk_overlap)
        per_file[fname] = len(ch_list)
        for idx, ch in enumerate(ch_list):
            ids.append(f"{fname}::chunk_{idx}")
            texts.append(ch)
            metas.append({"source": fname, "chunk": idx})
    col.add(ids=ids, documents=texts, metadatas=metas)

    def retrieve(query: str, k: int = 3) -> list[dict]:
        res = col.query(query_texts=[query], n_results=k)
        out = []
        for src, meta, doc, dist in zip(
            res["metadatas"][0], res["metadatas"][0], res["documents"][0], res["distances"][0]
        ):
            out.append({"source": src["source"], "chunk": meta["chunk"], "similarity": 1.0 - float(dist), "text": doc})
        return out

    return retrieve, len(ids), per_file


retrieve_400, tot_400, by_file_400 = build_rag_retriever(400, 60, "policies_400_60")
print("\n=== TASK 4a/4b: CHUNKING (400/60) ===")
print(f"  Total chunks: {tot_400} | Per file: {by_file_400}")

eval_df = pd.read_csv("data/raw/policy_eval.csv")
ans_df = eval_df[eval_df["expected_file"].notna() & (eval_df["expected_file"].astype(str).str.strip() != "")].copy()
unans_df = eval_df[~eval_df.index.isin(ans_df.index)].copy()

hit_at_3 = 0
top1_hit = 0
ans_top1_sims = []
for _, row in ans_df.iterrows():
    top3 = retrieve_400(row["question"], k=3)
    srcs3 = [x["source"] for x in top3]
    if row["expected_file"] in srcs3:
        hit_at_3 += 1
    if srcs3[0] == row["expected_file"]:
        top1_hit += 1
    ans_top1_sims.append(top3[0]["similarity"])

unans_top1_sims = [retrieve_400(row["question"], k=1)[0]["similarity"] for _, row in unans_df.iterrows()]

# Keyword baseline per file
policy_texts = load_policy_docs()
kw_correct = 0
for _, row in ans_df.iterrows():
    q_words = set(re.findall(r"[a-z]+", row["question"].lower())) - mock_llm.STOP
    best_f, best_cnt = None, -1
    for fname, ptxt in policy_texts:
        p_words = set(re.findall(r"[a-z]+", ptxt.lower())) - mock_llm.STOP
        shared = len(q_words & p_words)
        if shared > best_cnt or (shared == best_cnt and (best_f is None or fname < best_f)):
            best_cnt, best_f = shared, fname
    if best_f == row["expected_file"]:
        kw_correct += 1

print("=== TASK 4c: RETRIEVAL EVALUATION ===")
print(f"  Answerable (12): top-3 hits={hit_at_3}/12, top-1 hits={top1_hit}/12, sim range=[{min(ans_top1_sims):.3f}, {max(ans_top1_sims):.3f}], mean={np.mean(ans_top1_sims):.3f}")
print(f"  Unanswerable (4): top-1 sims={[round(s, 3) for s in unans_top1_sims]}")
print(f"  Keyword baseline top-1 correct: {kw_correct}/12")

threshold = round((min(ans_top1_sims) + max(unans_top1_sims)) / 2.0, 3)
print(f"  Chosen similarity threshold: {threshold:.3f} (margin window: {min(ans_top1_sims) - max(unans_top1_sims):.3f})")

def answer_question(question: str, threshold_val: float = threshold, grounded: bool = True):
    top3 = retrieve_400(question, k=3)
    best_sim = top3[0]["similarity"]
    if grounded and best_sim < threshold_val:
        return "I don't have enough information to answer that.", top3[0]["source"], best_sim, (row_exp := None)

    ctx_str = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in top3)
    if grounded:
        sys_msg = (
            "POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain enough information, say you do not have enough information."
        )
        usr_msg = f"CONTEXT:\n{ctx_str}\n\nQUESTION:\n{question}"
    else:
        sys_msg = "POLICY ASSISTANT. Answer the question."
        usr_msg = question

    ans_txt = call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}], temperature=0.0, max_tokens=300)
    return ans_txt, top3[0]["source"], best_sim, None

mock_llm.reset()
rag_rows = []
grounded_fact_hits = 0
unans_fallback_hits = 0

for _, row in eval_df.iterrows():
    q = row["question"]
    exp_f = "" if pd.isna(row["expected_file"]) else str(row["expected_file"]).strip()
    exp_fact = "" if pd.isna(row["expected_fact"]) else str(row["expected_fact"]).strip()
    top3 = retrieve_400(q, k=3)
    srcs3 = [x["source"] for x in top3]
    h3 = int(bool(exp_f and exp_f in srcs3))

    g_ans, t1_src, t1_sim, _ = answer_question(q, threshold_val=threshold, grounded=True)
    u_ans, _, _, _ = answer_question(q, threshold_val=threshold, grounded=False)

    if exp_f:
        if exp_fact.lower() in g_ans.lower():
            grounded_fact_hits += 1
    else:
        if g_ans.strip() == "I don't have enough information to answer that.":
            unans_fallback_hits += 1

    rag_rows.append({
        "question": q,
        "expected_file": exp_f,
        "top1_source": t1_src,
        "top1_similarity": round(t1_sim, 4),
        "hit_at_3": h3,
        "grounded_answer": g_ans,
        "ungrounded_answer": u_ans,
    })

pd.DataFrame(rag_rows).to_csv("outputs/rag_eval.csv", index=False)
print("=== TASK 4d: GROUNDED VS UNGROUNDED (400/60) ===")
print(f"  Grounded answerable fact hits: {grounded_fact_hits}/12 | Unanswerable exact fallbacks: {unans_fallback_hits}/4")

# Task 4e: Chunk size 200, overlap 30
retrieve_200, tot_200, _ = build_rag_retriever(200, 30, "policies_200_30")
fact_in_top3_200 = 0
ans_fact_200 = 0
for _, row in ans_df.iterrows():
    top3_200 = retrieve_200(row["question"], k=3)
    joined_200 = " ".join(x["text"] for x in top3_200).lower()
    efact = str(row["expected_fact"]).strip().lower()
    if efact in joined_200:
        fact_in_top3_200 += 1
    ctx_200 = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in top3_200)
    g200 = call_llm([
        {"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below."},
        {"role": "user", "content": f"CONTEXT:\n{ctx_200}\n\nQUESTION:\n{row['question']}"},
    ])
    if efact in g200.lower():
        ans_fact_200 += 1

print("=== TASK 4e: CHUNKING COMPARISON (200/30) ===")
print(f"  Total chunks (200/30): {tot_200} | Fact in top-3: {fact_in_top3_200}/12 | Grounded answers with fact: {ans_fact_200}/12")
