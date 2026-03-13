#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Sample:
    financebench_id: str
    question: str
    gold_answer: str
    doc_name: str
    company: str
    pdf_path: str


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def select_samples(
    rows: List[Dict[str, Any]],
    pdf_dir: Path,
    max_docs: int,
    selection_mode: str,
) -> List[Sample]:
    samples_by_doc: Dict[str, Sample] = {}

    for row in rows:
        doc_name = str(row.get("doc_name", "")).strip()
        if not doc_name or doc_name in samples_by_doc:
            continue

        pdf_path = pdf_dir / f"{doc_name}.pdf"
        if not pdf_path.exists():
            continue

        samples_by_doc[doc_name] = (
            Sample(
                financebench_id=str(row.get("financebench_id", "")),
                question=str(row.get("question", "")).strip(),
                gold_answer=str(row.get("answer", "")).strip(),
                doc_name=doc_name,
                company=str(row.get("company", "")).strip(),
                pdf_path=str(pdf_path.resolve()),
            )
        )

    samples = list(samples_by_doc.values())
    if selection_mode == "smallest":
        samples.sort(key=lambda x: (Path(x.pdf_path).stat().st_size, x.financebench_id))

    return samples[:max_docs]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def overlap_score(prediction: str, gold: str) -> float:
    pred_tokens = set(re.findall(r"[a-zA-Z0-9%.$,/-]+", normalize_text(prediction)))
    gold_tokens = set(re.findall(r"[a-zA-Z0-9%.$,/-]+", normalize_text(gold)))
    if not gold_tokens:
        return 0.0
    return len(pred_tokens & gold_tokens) / len(gold_tokens)


def pick_snippets_from_hits(hits: List[Any], max_snippets: int = 3) -> List[Dict[str, Any]]:
    snippets: List[Dict[str, Any]] = []
    for hit in hits:
        text = (getattr(hit, "content", None) or getattr(hit, "summary", None) or "").strip()
        if not text:
            continue
        snippets.append(
            {
                "unit_id": hit.unit_id,
                "score": round(float(getattr(hit, "score", 0.0)), 6),
                "role": getattr(hit, "role", ""),
                "text": text[:1200],
            }
        )
        if len(snippets) >= max_snippets:
            break
    return snippets


def get_eval_llm_config() -> Tuple[str, str]:
    from openkaas_eval.config import eval_config
    judge_cfg = eval_config.get_judge_config()
    return judge_cfg.api_key, judge_cfg.base_url


def _create_openai_client(base_url: str, api_key: str) -> Any:
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key=api_key)


def _call_chat_completion(
    *,
    client: Any,
    model: str,
    prompt: str,
    max_tokens: int,
) -> str:
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return (response.choices[0].message.content or "").strip()


def _looks_like_auth_error(err_msg: str) -> bool:
    msg = (err_msg or "").lower()
    return "401" in msg or "apikey not exist" in msg or "unauthorized" in msg


def build_llm_answer(
    question: str,
    snippets: List[Dict[str, Any]],
    llm_model: str,
    llm_base_url: str,
    llm_api_key: str,
    fallback_base_url: Optional[str] = None,
) -> Tuple[str, Optional[str], str]:
    if not llm_api_key:
        return "", "missing OPENKAAS_API_KEY", llm_base_url
    if not snippets:
        return "", "no retrieval snippets", llm_base_url

    try:
        client = _create_openai_client(base_url=llm_base_url, api_key=llm_api_key)
    except Exception as e:
        return "", f"openai client init failed: {e}", llm_base_url

    evidence_blocks = []
    for idx, snip in enumerate(snippets, start=1):
        evidence_blocks.append(f"[Evidence {idx}] {snip['text']}")
    evidence_text = "\n\n".join(evidence_blocks)

    prompt = (
        "Answer the financial question using only the evidence below. "
        "If evidence is insufficient, say so briefly.\n\n"
        f"Question:\n{question}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        "Return a short direct answer."
    )

    try:
        answer = _call_chat_completion(
            client=client,
            model=llm_model,
            prompt=prompt,
            max_tokens=256,
        )
        return answer, None, llm_base_url
    except Exception as e:
        err_msg = str(e)
        if fallback_base_url and fallback_base_url != llm_base_url and _looks_like_auth_error(err_msg):
            try:
                fb_client = _create_openai_client(base_url=fallback_base_url, api_key=llm_api_key)
                answer = _call_chat_completion(
                    client=fb_client,
                    model=llm_model,
                    prompt=prompt,
                    max_tokens=256,
                )
                return answer, None, fallback_base_url
            except Exception as fb_e:
                return "", f"primary_error={err_msg}; fallback_error={fb_e}", fallback_base_url
        return "", err_msg, llm_base_url


def parse_bool_from_text(text: str) -> Optional[bool]:
    m = re.search(r"\b(true|false)\b", (text or "").strip().lower())
    if not m:
        return None
    return m.group(1) == "true"


def judge_answer_equivalence(
    *,
    question: str,
    prediction: str,
    gold_answer: str,
    llm_model: str,
    llm_base_url: str,
    llm_api_key: str,
    fallback_base_url: Optional[str] = None,
) -> Tuple[Optional[bool], str, Optional[str], str]:
    if not llm_api_key:
        return None, "", "missing OPENKAAS_API_KEY", llm_base_url
    if not prediction:
        return None, "", "empty prediction", llm_base_url

    try:
        client = _create_openai_client(base_url=llm_base_url, api_key=llm_api_key)
    except Exception as e:
        return None, "", f"openai client init failed: {e}", llm_base_url

    prompt = f"""
You are an expert evaluator for financial QA.
Determine whether the model answer is equivalent to the gold answer.

Rules:
- Allow minor rounding differences that do not change conclusion.
- Accept equivalent forms (e.g. ratio/percentage/fraction) when meaning is consistent.
- If model answer is a correct superset of gold answer, mark True.
- Otherwise mark False.

Question: {question}
Model Answer: {prediction}
Gold Answer: {gold_answer}

Output ONLY one token: True or False.
""".strip()

    try:
        raw = _call_chat_completion(
            client=client,
            model=llm_model,
            prompt=prompt,
            max_tokens=16,
        )
        verdict = parse_bool_from_text(raw)
        return verdict, raw, None, llm_base_url
    except Exception as e:
        err_msg = str(e)
        if fallback_base_url and fallback_base_url != llm_base_url and _looks_like_auth_error(err_msg):
            try:
                fb_client = _create_openai_client(base_url=fallback_base_url, api_key=llm_api_key)
                raw = _call_chat_completion(
                    client=fb_client,
                    model=llm_model,
                    prompt=prompt,
                    max_tokens=16,
                )
                verdict = parse_bool_from_text(raw)
                return verdict, raw, None, fallback_base_url
            except Exception as fb_e:
                return None, "", f"primary_error={err_msg}; fallback_error={fb_e}", fallback_base_url
        return None, "", err_msg, llm_base_url


async def run(args: argparse.Namespace) -> Dict[str, Any]:
    os.environ["OPENKAAS_RUNTIME_TMP_DIR"] = str(args.runtime_tmp_dir.resolve())
    args.runtime_tmp_dir.mkdir(parents=True, exist_ok=True)
    args.persist_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if str(args.openkaas_src) not in sys.path:
        sys.path.insert(0, str(args.openkaas_src))

    from openkaas.app import create_engine
    from openkaas.core.extractor.manual import ManualExtractor
    from openkaas.utils.config import config as runtime_config

    if args.disable_manual_summary_llm:
        # Keep manual extraction structure, but avoid per-node LLM summary calls.
        def _fallback_summary(
            self: ManualExtractor,
            *,
            scope: str,
            content: str,
            fallback: str,
            doc_config: Any,
        ) -> str:
            return fallback

        ManualExtractor._generate_summary = _fallback_summary  # type: ignore[assignment]

    rows = read_jsonl(args.dataset_jsonl)
    samples = select_samples(rows, args.pdf_dir, args.max_docs, args.selection_mode)
    if len(samples) < args.max_docs:
        raise RuntimeError(
            f"Only found {len(samples)} available samples with local PDFs, expected {args.max_docs}."
        )

    engine = create_engine(
        persist_dir=str(args.persist_dir),
        config_path=str(args.openkaas_config),
        enable_logging=False,
    )

    ingest_results: List[Dict[str, Any]] = []
    for i, sample in enumerate(samples, start=1):
        print(f"[Ingest {i}/{len(samples)}] {sample.doc_name}")
        attr = {
            "title": sample.doc_name,
            "high_quality": False,
            "manual_extractor": {
                "chunk_size_max": args.markdown_chunk_size,
                "split_max_level": args.manual_split_max_level,
            },
        }
        artifact = await engine.ingest_document(
            obs_key=sample.pdf_path,
            file_format="pdf",
            business_type=args.business_type,
            kb_id=args.kb_id,
            attr=attr,
        )
        ingest_results.append(
            {
                "doc_name": sample.doc_name,
                "artifact_id": artifact.id,
                "unit_count": artifact.unit_count,
            }
        )

    retrieval_results: List[Dict[str, Any]] = []
    for i, sample in enumerate(samples, start=1):
        print(f"[Retrieve {i}/{len(samples)}] {sample.financebench_id}")
        search = await engine.tools.search(sample.question, kb_id=args.kb_id, top_k=args.top_k)
        snippets = pick_snippets_from_hits(search.items, max_snippets=args.max_snippets)
        retrieval_results.append(
            {
                **asdict(sample),
                "search_hits": [
                    {
                        "unit_id": h.unit_id,
                        "role": h.role,
                        "score": round(float(h.score), 6),
                        "summary": (h.summary or "")[:300],
                    }
                    for h in search.items
                ],
                "snippets": snippets,
            }
        )

    eval_llm_api_key, eval_llm_base_url = get_eval_llm_config()
    eval_llm_fallback_base_url = os.getenv("OPENKAAS_FALLBACK_BASE_URL", "").strip()
    if not eval_llm_fallback_base_url:
        from openkaas_eval.config import eval_config
        eval_llm_fallback_base_url = eval_config.get_openkaas_sdk_config().get_llm_config().base_url
    answer_results: List[Dict[str, Any]] = []
    eval_results: List[Dict[str, Any]] = []
    qa_results: List[Dict[str, Any]] = []

    for i, item in enumerate(retrieval_results, start=1):
        print(f"[Answer {i}/{len(retrieval_results)}] {item['financebench_id']}")
        prediction, answer_error, answer_used_base_url = build_llm_answer(
            question=item["question"],
            snippets=item["snippets"],
            llm_model=args.answer_model,
            llm_base_url=eval_llm_base_url,
            llm_api_key=eval_llm_api_key,
            fallback_base_url=eval_llm_fallback_base_url,
        )
        answer_results.append(
            {
                "financebench_id": item["financebench_id"],
                "prediction": prediction,
                "answer_error": answer_error,
                "used_base_url": answer_used_base_url,
            }
        )

        print(f"[Judge {i}/{len(retrieval_results)}] {item['financebench_id']}")
        judge_verdict, judge_raw, judge_error, judge_used_base_url = judge_answer_equivalence(
            question=item["question"],
            prediction=prediction,
            gold_answer=item["gold_answer"],
            llm_model=args.judge_model,
            llm_base_url=eval_llm_base_url,
            llm_api_key=eval_llm_api_key,
            fallback_base_url=eval_llm_fallback_base_url,
        )
        eval_results.append(
            {
                "financebench_id": item["financebench_id"],
                "judge_verdict": judge_verdict,
                "judge_raw": judge_raw,
                "judge_error": judge_error,
                "used_base_url": judge_used_base_url,
            }
        )

        qa_results.append(
            {
                **item,
                "prediction": prediction,
                "answer_error": answer_error,
                "answer_used_base_url": answer_used_base_url,
                "judge_verdict": judge_verdict,
                "judge_raw": judge_raw,
                "judge_error": judge_error,
                "judge_used_base_url": judge_used_base_url,
                "overlap_score": round(overlap_score(prediction, item["gold_answer"]), 4),
            }
        )

    avg_overlap = 0.0
    if qa_results:
        avg_overlap = sum(x["overlap_score"] for x in qa_results) / len(qa_results)
    valid_judges = [x["judge_verdict"] for x in qa_results if x["judge_verdict"] is not None]
    judge_true_count = sum(1 for x in valid_judges if x)
    judge_acc = (judge_true_count / len(valid_judges)) if valid_judges else 0.0

    return {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "kb_id": args.kb_id,
        "business_type": args.business_type,
        "dataset_jsonl": str(args.dataset_jsonl),
        "pdf_dir": str(args.pdf_dir),
        "openkaas_config": str(args.openkaas_config),
        "openkaas_src": str(args.openkaas_src),
        "answer_llm": {
            "base_url": eval_llm_base_url,
            "fallback_base_url": eval_llm_fallback_base_url,
            "answer_model": args.answer_model,
            "judge_model": args.judge_model,
            "using_api_key": bool(eval_llm_api_key),
        },
        "ingest_results": ingest_results,
        "retrieval_results": retrieval_results,
        "answer_results": answer_results,
        "eval_results": eval_results,
        "qa_results": qa_results,
        "metrics": {
            "sample_count": len(qa_results),
            "avg_overlap_score": round(avg_overlap, 4),
            "judge_coverage": len(valid_judges),
            "judge_true_count": judge_true_count,
            "judge_accuracy": round(judge_acc, 4),
        },
    }


def write_report(report: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append(f"# OpenKAAS FinanceBench 5-PDF Run ({report['run_at']})")
    lines.append("")
    lines.append(f"- kb_id: `{report['kb_id']}`")
    lines.append(f"- sample_count: `{report['metrics']['sample_count']}`")
    lines.append(f"- avg_overlap_score: `{report['metrics']['avg_overlap_score']}`")
    lines.append(f"- judge_accuracy: `{report['metrics']['judge_accuracy']}`")
    lines.append(f"- answer_model: `{report['answer_llm']['answer_model']}`")
    lines.append(f"- judge_model: `{report['answer_llm']['judge_model']}`")
    lines.append(f"- answer_llm_base_url: `{report['answer_llm']['base_url']}`")
    lines.append("")
    lines.append("| financebench_id | doc_name | overlap_score | judge_verdict | prediction |")
    lines.append("|---|---|---:|---:|---|")
    for item in report["qa_results"]:
        pred = normalize_text(item["prediction"])[:180].replace("|", " ")
        lines.append(
            f"| {item['financebench_id']} | {item['doc_name']} | {item['overlap_score']} | {item['judge_verdict']} | {pred} |"
        )
    lines.append("")
    lines.append(f"JSON report: `{json_path}`")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    default_openkaas_src = Path("/Users/a1234/project/openkaas_framework/openkaas/src")
    default_config = root / "configs" / "openkaas_eval.toml"
    default_run_dir = root / "tmp" / "financebench_chain"
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = default_run_dir / run_stamp

    parser = argparse.ArgumentParser(
        description="Import 5 FinanceBench PDFs into OpenKAAS and run matching question tests."
    )
    parser.add_argument(
        "--dataset-jsonl",
        type=Path,
        default=root / "financebench" / "data" / "financebench_open_source.jsonl",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=root / "financebench" / "pdfs",
    )
    parser.add_argument(
        "--openkaas-src",
        type=Path,
        default=default_openkaas_src,
    )
    parser.add_argument(
        "--openkaas-config",
        type=Path,
        default=default_config,
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=root / "tmp" / "openkaas_persist",
    )
    parser.add_argument(
        "--runtime-tmp-dir",
        type=Path,
        default=root / "tmp" / "openkaas_runtime",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_dir,
    )
    parser.add_argument("--kb-id", default=f"financebench_5pdf_{run_stamp}")
    parser.add_argument("--business-type", default="manual")
    parser.add_argument("--max-docs", type=int, default=5)
    parser.add_argument(
        "--selection-mode",
        choices=["smallest", "dataset"],
        default="smallest",
        help="Choose PDF samples by smallest file size or dataset order.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-snippets", type=int, default=3)
    parser.add_argument("--markdown-chunk-size", type=int, default=2400)
    parser.add_argument("--markdown-chunk-overlap", type=int, default=150)
    parser.add_argument("--manual-split-max-level", type=int, default=2)
    parser.add_argument(
        "--disable-manual-summary-llm",
        action="store_true",
        help="Disable ManualExtractor per-node LLM summaries for faster runs.",
    )
    parser.add_argument("--answer-model", default="glm-5")
    parser.add_argument("--judge-model", default="glm-5")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = asyncio.run(run(args))
    write_report(report, args.output_dir)
    print("")
    print(f"Run finished. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
