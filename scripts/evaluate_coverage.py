"""Compare corpus coverage and retrieval diagnostics; never score new answers."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT, MODEL_DIRS
from retrieval import LegalRetriever, ExpandedRetriever, build_rag_input
from transformers import AutoTokenizer


def evaluate():
    questions = json.loads((ROOT / "evaluation/coverage_questions.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIRS["M2"] / "best_model", local_files_only=True)
    output = {"description": "Development probes, not held-out evaluation. Citation and keyword diagnostics do not verify legal relevance.", "corpora": {}}
    for name, retriever in [("original", LegalRetriever()), ("expanded", ExpandedRetriever())]:
        results = []
        for item in questions:
            ids, evidence = build_rag_input(item["question"], retriever.retrieve(item["question"]), tokenizer)
            target = item["target_citation"]
            matching = [entry for entry in evidence if entry["citation"] == target]
            results.append({**item, "target_document_present": bool((retriever.corpus.citation == target).any()),
                "target_document_hit_at_3": bool(matching), "input_tokens": len(ids),
                "terms_present_in_supplied_target_excerpt": any(all(term.lower() in entry["used_text"].lower()
                    for term in item["evidence_terms"]) for entry in matching),
                "retrieved_evidence": evidence, "manual_relevance_review": "Not yet annotated"})
        output["corpora"][name] = {"passages": len(retriever.corpus), "documents": int(retriever.corpus.document_id.nunique()),
            "probe_count": len(results),
            "distinct_target_documents_present": len({x["target_citation"] for x in results if x["target_document_present"]}),
            "questions_with_target_document_present": sum(x["target_document_present"] for x in results),
            "questions_with_target_document_hit_at_3": sum(x["target_document_hit_at_3"] for x in results), "questions": results}
        print(name, {k: v for k, v in output["corpora"][name].items() if k != "questions"}, flush=True)
    destination = ROOT / "reports/coverage_evaluation.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    evaluate()
